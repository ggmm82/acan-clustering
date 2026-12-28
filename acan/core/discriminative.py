"""Unified Discriminative Concept-Indexed Exponential-Family Operator (ACAN 14).

Refines a shared canonical target/symbol basis ``E in R^{V x d}`` and a concept-modulated
exponential-family natural parameter ``theta(x, S)`` directly by exact log-likelihood residuals
(pure NumPy/SciPy BLAS, zero PyTorch dependency):

    p(v | x, S) = softmax_v( s_0 log pi_v
                           + s_1 log(p_graph(v | x) / pi_v)
                           + s_2 (<theta(x, S), E_v> + b_v - log pi_v) )

The exact same operator unifies both domains:
- On relational tabular datasets (``V <= 512``), it computes exact full-vocabulary softmax
  gradients directly over standardized numeric features (and concept responsibilities ``q_c(x)``),
  initialized from the centered Helmert unit simplex.
- On high-cardinality symbolic / causal text tables (``V > 512``), it ties the shared canonical
  symbol basis ``E`` across both context symbols ``S = (s_0, ..., s_{m-1})`` (plus causal
  salience-weighted multi-scale traces over ``E``) and target outcomes ``y``, using provably
  unbiased Bengio & Senecal sampled softmax (exact zero expected gradient at the full-vocabulary
  MLE) with sparse CSR gradient reduction and SparseAdam updates touching only active symbols.

Acceptance into the final predictive reading is strictly gated by ACAN's paired 1-SE + AIC
optimism rule on held-out calibration rows.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.signal import lfilter


DEFAULT_TRACE_HORIZONS = (12, 64)
DEFAULT_SALIENT_HORIZONS = (4, 16)


def salience_threshold(salience, prior=None, quantile=0.60):
    """Data-driven salience threshold tau from the corpus unigram-weighted salience distribution."""
    if salience is None or not len(salience):
        return 0.50
    sal = np.asarray(salience, dtype=np.float64).reshape(-1)
    mask = sal > 0.0
    if not mask.any():
        return 0.50
    s_valid = sal[mask]
    if prior is not None and len(prior) == len(sal):
        w = np.maximum(np.asarray(prior, dtype=np.float64).reshape(-1)[mask], 0.0)
        tot = float(w.sum())
        if tot > 0.0:
            order = np.argsort(s_valid, kind='stable')
            cdf = np.cumsum(w[order]) / tot
            idx = int(np.searchsorted(cdf, float(quantile)))
            idx = min(max(idx, 0), len(order) - 1)
            return float(np.clip(s_valid[order[idx]], 0.30, 0.70))
    return float(np.clip(np.quantile(s_valid, float(quantile)), 0.30, 0.70))


def _trace_exclusive_f64(x, horizon, initial):
    """Exclusive 1-pole exponential trace in float64 matching CausalTabularTextEncoder._trace."""
    alpha = 1.0 / float(horizon)
    init = np.asarray(initial, dtype=np.float64).reshape(1, -1)
    inc, _ = lfilter([alpha], [1.0, alpha - 1.0], np.asarray(x, dtype=np.float64),
                     axis=0, zi=(1.0 - alpha) * init)
    return np.vstack((init, inc[:-1])).astype(np.float32), inc[-1].copy()


def initial_trace_state(d_emb, horizons=DEFAULT_TRACE_HORIZONS, k_lags=5,
                        sal_horizons=(), sal_tau=0.50):
    """Constant O(d) streaming state for symbolic lags, regular traces, and salient-only frozen traces."""
    d_emb = int(d_emb)
    horizons = tuple(int(h) for h in (horizons or ()))
    sal_horizons = tuple(int(h) for h in (sal_horizons or ()))
    return dict(
        history=[],
        k_lags=int(k_lags),
        horizons=horizons,
        ema_num={h: np.zeros(d_emb, dtype=np.float64) for h in horizons},
        ema_den={h: 0.0 for h in horizons},
        sal_horizons=sal_horizons,
        sal_tau=float(sal_tau),
        sal_num={h: np.zeros(d_emb, dtype=np.float64) for h in sal_horizons},
        sal_den={h: 0.0 for h in sal_horizons},
    )


def step_symbolic_state(state, token, E, salience, eos=0):
    """Advance symbolic causal state by one token in O(d), returning (lags_row, traces_list, next_state).

    Matches ``extract_symbolic_block`` to floating-point precision for exact bulk/cursor parity.
    """
    tok = int(token)
    k_lags = int(state['k_lags'])
    horizons = state['horizons']
    sal_horizons = state.get('sal_horizons') or ()
    sal_tau = float(state.get('sal_tau', 0.50))
    hist = list(state['history'])
    hist.append(tok)
    lags = np.full(k_lags, -1, dtype=np.int32)
    for lag in range(k_lags):
        if len(hist) > lag:
            lags[lag] = int(hist[-1 - lag])
    floor = np.float32(1e-6)
    traces = [
        (state['ema_num'][h].astype(np.float32) / max(np.float32(state['ema_den'][h]), floor))
        for h in horizons
    ]
    for h in sal_horizons:
        traces.append(
            state['sal_num'][h].astype(np.float32) / max(np.float32(state['sal_den'][h]), floor)
        )
    if tok == int(eos):
        next_state = initial_trace_state(
            E.shape[1], horizons=horizons, k_lags=k_lags,
            sal_horizons=sal_horizons, sal_tau=sal_tau,
        )
    else:
        g_t = float(salience[tok]) if salience is not None else 1.0
        w_e = (np.float32(g_t) * E[tok]).astype(np.float64)
        ema_num = {}
        ema_den = {}
        for h in horizons:
            alpha = 1.0 / float(h)
            ema_num[h] = (1.0 - alpha) * state['ema_num'][h] + alpha * w_e
            ema_den[h] = (1.0 - alpha) * state['ema_den'][h] + alpha * g_t
        sal_num = {}
        sal_den = {}
        is_sal = (g_t >= sal_tau)
        for h in sal_horizons:
            if is_sal:
                alpha = 1.0 / float(h)
                sal_num[h] = (1.0 - alpha) * state['sal_num'][h] + alpha * w_e
                sal_den[h] = (1.0 - alpha) * state['sal_den'][h] + alpha * g_t
            else:
                sal_num[h] = state['sal_num'][h].copy()
                sal_den[h] = float(state['sal_den'][h])
        next_state = dict(
            history=hist[-k_lags:],
            k_lags=k_lags,
            horizons=horizons,
            ema_num=ema_num,
            ema_den=ema_den,
            sal_horizons=sal_horizons,
            sal_tau=sal_tau,
            sal_num=sal_num,
            sal_den=sal_den,
        )
    return lags, traces, next_state


def extract_symbolic_block(tokens, E, salience, horizons=DEFAULT_TRACE_HORIZONS,
                           k_lags=5, eos=0, state=None,
                           sal_horizons=(), sal_tau=0.50):
    """Extract causal (lags, traces) for a sequence ``tokens`` resetting strictly after every ``eos``.

    Returns ``(lags (T, k_lags) int32, traces [list of (T, d) float32], next_state)`` where
    ``traces`` concatenates ``[regular_traces..., salient_frozen_traces...]``.
    """
    ids = np.asarray(tokens, dtype=np.int64).reshape(-1)
    T = len(ids)
    d = int(E.shape[1])
    horizons = tuple(int(h) for h in (horizons or ()))
    sal_horizons = tuple(int(h) for h in (sal_horizons or ()))
    n_total = len(horizons) + len(sal_horizons)
    if state is None:
        state = initial_trace_state(
            d, horizons=horizons, k_lags=k_lags,
            sal_horizons=sal_horizons, sal_tau=sal_tau,
        )
    if T == 0:
        return (
            np.zeros((0, k_lags), dtype=np.int32),
            [np.zeros((0, d), dtype=np.float32) for _ in range(n_total)],
            state,
        )

    def _segment(seg, st):
        t_len = len(seg)
        hist = st['history']
        recent = np.concatenate((np.asarray(hist, dtype=np.int64), seg))
        lags = np.full((t_len, k_lags), -1, dtype=np.int32)
        for lag in range(k_lags):
            start = max(lag - len(hist), 0)
            if t_len > start:
                lags[start:, lag] = recent[len(hist) + start - lag:len(recent) - lag].astype(np.int32)
        gs = (salience[seg] if salience is not None else np.ones(t_len, dtype=np.float32)).astype(np.float32)
        w_e = (gs[:, None] * E[seg]).astype(np.float32)
        tr_list = []
        ema_num = {}
        ema_den = {}
        floor = np.float32(1e-6)
        for h in horizons:
            num, carry_n = _trace_exclusive_f64(w_e, h, st['ema_num'][h])
            den, carry_d = _trace_exclusive_f64(gs[:, None], h, np.array([st['ema_den'][h]], dtype=np.float64))
            ema_num[h] = carry_n
            ema_den[h] = float(carry_d[0])
            tr_list.append((num / np.maximum(den, floor)).astype(np.float32))

        sal_num = {}
        sal_den = {}
        if sal_horizons:
            valid_s = (seg != int(eos)) & (gs >= float(sal_tau))
            high_idx = np.flatnonzero(valid_s)
            if len(high_idx):
                w_eh = w_e[high_idx]
                g_h = gs[high_idx][:, None]
                idx_map = np.searchsorted(high_idx, np.arange(t_len), side='left')
                for h in sal_horizons:
                    num_e, carry_n = _trace_exclusive_f64(w_eh, h, st['sal_num'][h])
                    den_e, carry_d = _trace_exclusive_f64(g_h, h, np.array([st['sal_den'][h]], dtype=np.float64))
                    sal_num[h] = carry_n
                    sal_den[h] = float(carry_d[0])
                    num_all = np.vstack((num_e, carry_n.astype(np.float32).reshape(1, -1)))
                    den_all = np.vstack((den_e, carry_d.astype(np.float32).reshape(1, -1)))
                    tr_list.append((num_all / np.maximum(den_all, floor)).astype(np.float32)[idx_map])
            else:
                for h in sal_horizons:
                    sal_num[h] = st['sal_num'][h].copy()
                    sal_den[h] = float(st['sal_den'][h])
                    vec = (sal_num[h].astype(np.float32) / max(np.float32(sal_den[h]), floor))
                    tr_list.append(np.broadcast_to(vec[None, :], (t_len, d)).copy())

        nxt = dict(
            history=recent[-k_lags:].tolist(),
            k_lags=k_lags,
            horizons=horizons,
            ema_num=ema_num,
            ema_den=ema_den,
            sal_horizons=sal_horizons,
            sal_tau=float(sal_tau),
            sal_num=sal_num,
            sal_den=sal_den,
        )
        return lags, tr_list, nxt

    cuts = np.flatnonzero(ids == int(eos)) + 1
    if not len(cuts):
        return _segment(ids, state)
    lag_parts, tr_parts = [], [[] for _ in range(n_total)]
    offset = 0
    for stop in cuts:
        lg, trs, state = _segment(ids[offset:stop], state)
        lag_parts.append(lg)
        for hi, arr in enumerate(trs):
            tr_parts[hi].append(arr)
        state = initial_trace_state(
            d, horizons=horizons, k_lags=k_lags,
            sal_horizons=sal_horizons, sal_tau=sal_tau,
        )
        offset = int(stop)
    if offset < T:
        lg, trs, state = _segment(ids[offset:], state)
        lag_parts.append(lg)
        for hi, arr in enumerate(trs):
            tr_parts[hi].append(arr)
    return (
        np.vstack(lag_parts),
        [np.vstack(parts) for parts in tr_parts],
        state,
    )


def recompute_traces_from_lags(E, lags_col0, salience, doc_starts, horizons=DEFAULT_TRACE_HORIZONS):
    """Fast vectorized causal traces over CURRENT learned E for a chunk with ``doc_starts`` flags."""
    n = len(lags_col0)
    d = int(E.shape[1])
    horizons = tuple(int(h) for h in (horizons or ()))
    if not n or not horizons:
        return [np.zeros((n, d), dtype=np.float32) for _ in horizons]
    outs = [np.zeros((n, d), dtype=np.float32) for _ in horizons]
    starts = np.flatnonzero(doc_starts)
    if not len(starts) or starts[0] != 0:
        starts = np.r_[0, starts]
    ends = np.r_[starts[1:], n]
    floor = np.float32(1e-6)
    zero_vec = np.zeros(d, dtype=np.float64)
    zero_sc = np.zeros(1, dtype=np.float64)
    for a, b in zip(starts, ends):
        a, b = int(a), int(b)
        if b - a <= 1:
            continue
        seg = lags_col0[a:b]
        valid = seg >= 0
        if not valid.all():
            seg = np.where(valid, seg, 0)
        gs = (salience[seg] if salience is not None else np.ones(b - a, dtype=np.float32)).astype(np.float32)
        if not valid.all():
            gs = np.where(valid, gs, np.float32(0.0))
        w_e = (gs[:, None] * E[seg]).astype(np.float32)
        for hi, h in enumerate(horizons):
            num, _ = _trace_exclusive_f64(w_e, h, zero_vec)
            den, _ = _trace_exclusive_f64(gs[:, None], h, zero_sc)
            outs[hi][a:b] = (num / np.maximum(den, floor)).astype(np.float32)
    return outs


def recompute_salient_traces_from_lags(E, lags_col0, salience, doc_starts,
                                       horizons=DEFAULT_SALIENT_HORIZONS, sal_tau=0.50,
                                       eos=0, return_last_id=False):
    """Fast vectorized salient-only frozen traces over live E.

    Updates ONLY on content tokens with ``salience[w] >= sal_tau`` (and ``w != eos``);
    freezes state across stopwords, punctuation, and filler. Optionally returns the
    most recent salient token ID prior to each position for 1-step Jacobian gradient flow.
    """
    n = len(lags_col0)
    d = int(E.shape[1])
    horizons = tuple(int(h) for h in (horizons or ()))
    last_ids = np.full(n, -1, dtype=np.int32) if return_last_id else None
    if not n or not horizons:
        outs = [np.zeros((n, d), dtype=np.float32) for _ in horizons]
        return (outs, last_ids) if return_last_id else outs
    outs = [np.zeros((n, d), dtype=np.float32) for _ in horizons]
    starts = np.flatnonzero(doc_starts)
    if not len(starts) or starts[0] != 0:
        starts = np.r_[0, starts]
    ends = np.r_[starts[1:], n]
    floor = np.float32(1e-6)
    zero_v = np.zeros(d, dtype=np.float64)
    zero_s = np.zeros(1, dtype=np.float64)
    tau = float(sal_tau)
    eos_i = int(eos)
    for a, b in zip(starts, ends):
        a, b = int(a), int(b)
        seg_len = b - a
        if seg_len <= 1:
            continue
        seg = lags_col0[a:b]
        valid = (seg >= 0) & (seg != eos_i)
        seg_safe = np.where(valid, seg, 0)
        gs = (salience[seg_safe] if salience is not None else np.ones(seg_len, dtype=np.float32)).astype(np.float32)
        high_idx = np.flatnonzero(valid & (gs >= tau))
        if not len(high_idx):
            continue
        toks_h = seg_safe[high_idx]
        g_h = gs[high_idx][:, None]
        wE_h = (g_h * E[toks_h]).astype(np.float32)
        idx_map = np.searchsorted(high_idx, np.arange(seg_len), side='left')
        if return_last_id:
            has_prev = idx_map > 0
            if has_prev.any():
                last_ids[a:b][has_prev] = toks_h[idx_map[has_prev] - 1].astype(np.int32)
        for hi, h in enumerate(horizons):
            num_excl, carry_n = _trace_exclusive_f64(wE_h, h, zero_v)
            den_excl, carry_d = _trace_exclusive_f64(g_h, h, zero_s)
            num_all = np.vstack((num_excl, carry_n.astype(np.float32).reshape(1, -1)))
            den_all = np.vstack((den_excl, carry_d.astype(np.float32).reshape(1, -1)))
            vec_all = (num_all / np.maximum(den_all, floor)).astype(np.float32)
            outs[hi][a:b] = vec_all[idx_map]
    return (outs, last_ids) if return_last_id else outs



class SparseAdam:
    """Exact sparse bias-corrected AdamW touching only active row indices per batch."""

    def __init__(self, shape, lr=4e-3, beta1=0.9, beta2=0.99, eps=1e-6, wd=1e-4):
        self.m = np.zeros(shape, dtype=np.float32)
        self.v = np.zeros(shape, dtype=np.float32)
        self.step_id = np.zeros(shape[0], dtype=np.int32)
        self.lr = np.float32(lr)
        self.b1 = np.float32(beta1)
        self.b2 = np.float32(beta2)
        self.eps = np.float32(eps)
        self.wd = np.float32(wd)
        steps = np.arange(4097, dtype=np.float64)
        self._inv_bc1 = (1.0 / np.maximum(1.0 - float(beta1) ** steps, 1e-12)).astype(np.float32)
        self._inv_bc2 = (1.0 / np.maximum(1.0 - float(beta2) ** steps, 1e-12)).astype(np.float32)

    def update(self, param, u_ids, grad_u, lr_scale=1.0):
        if not len(u_ids):
            return
        inv_bc1 = getattr(self, '_inv_bc1', None)
        if inv_bc1 is None:
            steps = np.arange(4097, dtype=np.float64)
            inv_bc1 = (1.0 / np.maximum(1.0 - float(self.b1) ** steps, 1e-12)).astype(np.float32)
            self._inv_bc1 = inv_bc1
            self._inv_bc2 = (1.0 / np.maximum(1.0 - float(self.b2) ** steps, 1e-12)).astype(np.float32)
        self.step_id[u_ids] += 1
        t_idx = np.minimum(self.step_id[u_ids], 4096)
        om1 = np.float32(1.0) - self.b1
        om2 = np.float32(1.0) - self.b2
        m_u = self.b1 * self.m[u_ids] + om1 * grad_u
        v_u = self.b2 * self.v[u_ids] + om2 * (grad_u * grad_u)
        self.m[u_ids] = m_u
        self.v[u_ids] = v_u
        ibc1 = inv_bc1[t_idx]
        ibc2 = self._inv_bc2[t_idx]
        if param.ndim == 2:
            ibc1 = ibc1[:, None]
            ibc2 = ibc2[:, None]
        eff_lr = np.float32(float(self.lr) * float(lr_scale))
        if self.wd > 0:
            param[u_ids] *= np.float32(1.0 - float(eff_lr) * float(self.wd))
        param[u_ids] += eff_lr * (m_u * ibc1) / (np.sqrt(v_u * ibc2) + self.eps)


class DenseAdam:
    """Standard decoupled bias-corrected AdamW in float32."""

    def __init__(self, shape, lr=4e-3, beta1=0.9, beta2=0.99, eps=1e-6, wd=1e-4):
        self.m = np.zeros(shape, dtype=np.float32)
        self.v = np.zeros(shape, dtype=np.float32)
        self.t = 0
        self.lr = np.float32(lr)
        self.b1 = np.float32(beta1)
        self.b2 = np.float32(beta2)
        self.eps = np.float32(eps)
        self.wd = np.float32(wd)

    def update(self, param, grad, lr_scale=1.0):
        self.t += 1
        om1 = np.float32(1.0) - self.b1
        om2 = np.float32(1.0) - self.b2
        self.m = self.b1 * self.m + om1 * grad
        self.v = self.b2 * self.v + om2 * (grad * grad)
        bc1 = np.float32(1.0 - float(self.b1) ** self.t)
        bc2 = np.float32(1.0 - float(self.b2) ** self.t)
        eff_lr = np.float32(float(self.lr) * float(lr_scale))
        if self.wd > 0:
            param *= np.float32(1.0 - float(eff_lr) * float(self.wd))
        param += eff_lr * (self.m / bc1) / (np.sqrt(self.v / bc2) + self.eps)


class ConceptExponentialFamily:
    """Unified discriminative SwiGLU Concept-FiLM exponential-family operator (pure NumPy/SciPy)."""

    def __init__(self, vocab, d_emb, *, k_lags=0, horizons=(), sal_horizons=(), sal_tau=0.50,
                 use_swiglu=True, d_num=0, k_concepts=0, concept_level=-1, h_dim=None,
                 init_E=None, init_b=None, prior=None, salience=None, lr=4e-3, k_neg=384,
                 seed=0, eos=0):
        rng = np.random.default_rng(int(seed))
        self.vocab = int(vocab)
        self.d = int(d_emb)
        self.eos = int(eos)
        self.k_lags = max(0, int(k_lags))
        self.horizons = tuple(int(h) for h in (horizons or ())) if self.k_lags > 0 else ()
        self.sal_horizons = tuple(int(h) for h in (sal_horizons or ())) if self.k_lags > 0 else ()
        self.sal_tau = float(sal_tau)
        self.use_swiglu = bool(use_swiglu)
        self.n_reg_traces = len(self.horizons)
        self.n_sal_traces = len(self.sal_horizons)
        self.n_traces = self.n_reg_traces + self.n_sal_traces
        self.d_num = max(0, int(d_num))
        self.k_concepts = max(0, int(k_concepts))
        self.concept_level = int(concept_level) if self.k_concepts > 0 else -1
        self.D_u = (self.k_lags + self.n_traces) * self.d + self.d_num
        if h_dim is None:
            if self.use_swiglu and self.vocab > 512:
                h_dim = int(min(384, max(64, 3 * self.d)))
            elif self.d_num > 0 and self.k_lags > 0:
                h_dim = int(min(256, max(128, 2 * self.d)))
            else:
                h_dim = int(min(256, max(64, 2 * self.d)))
        self.H = int(h_dim)
        self.k_neg = int(min(max(64, int(k_neg)), max(self.vocab - 1, 1)))
        self.use_sampled = self.vocab > 512
        if self.d_num > 0 and self.k_lags > 0:
            # Energy-matched scaling so multi-concept bank + delta binding have O(1) parity with lags/traces.
            sym_blocks = max(self.k_lags + self.n_traces, 1)
            self.num_scale = np.float32(min(1.0, np.sqrt(float(sym_blocks) / float(self.d_num))))
        elif self.d_num > 0:
            self.num_scale = np.float32(1.0 / np.sqrt(max(self.d_num, 1)))
        else:
            self.num_scale = np.float32(1.0)
        self.salience = None if salience is None else np.asarray(salience, dtype=np.float32)

        if init_E is not None:
            self.E = np.array(init_E, dtype=np.float32, copy=True)
        else:
            self.E = (rng.standard_normal((self.vocab, self.d)) * np.sqrt(1.0 / max(self.d, 1))).astype(np.float32)
        if init_b is not None:
            self.b = np.array(init_b, dtype=np.float32, copy=True).reshape(-1)
        else:
            self.b = np.zeros(self.vocab, dtype=np.float32)

        # Proposal distribution q(v) propto prior(v)^0.75 for exact unbiased sampled softmax
        if prior is not None:
            pr = np.maximum(np.asarray(prior, dtype=np.float64).reshape(-1), 1e-12)
            pr = pr / pr.sum()
        else:
            pr = np.full(self.vocab, 1.0 / max(self.vocab, 1), dtype=np.float64)
        self.prior = pr.astype(np.float64)
        self._set_proposal(pr)

        self.W_lin = np.zeros((self.D_u, self.d), dtype=np.float32)
        self.W1 = (rng.standard_normal((self.D_u, self.H)) * np.sqrt(2.0 / max(self.D_u, 1))).astype(np.float32)
        self.b1 = np.zeros(self.H, dtype=np.float32)
        if self.use_swiglu:
            self.Wv = (rng.standard_normal((self.D_u, self.H)) * np.sqrt(1.0 / max(self.D_u, 1))).astype(np.float32)
            self.bv = np.zeros(self.H, dtype=np.float32)
        else:
            self.Wv = None
            self.bv = None
        self.W2 = (rng.standard_normal((self.H, self.d)) * np.sqrt(1.0 / max(self.H, 1))).astype(np.float32)
        self.gamma = np.full(self.d, 2.0, dtype=np.float32)

        # Concept-FiLM modulation parameters tied to ACAN's hierarchical concept layer
        self.G = np.ones((self.k_concepts, self.H), dtype=np.float32) if self.k_concepts else None
        self.B_concept = np.zeros((self.k_concepts, self.d), dtype=np.float32) if self.k_concepts else None

        self.lr = float(lr)
        self.opt_E = SparseAdam(self.E.shape, lr=lr * 1.5, wd=1e-4)
        self.opt_b = SparseAdam(self.b.shape, lr=lr * 1.5, wd=0.0)
        self.opt_Wlin = DenseAdam(self.W_lin.shape, lr=lr, wd=1e-4)
        self.opt_W1 = DenseAdam(self.W1.shape, lr=lr, wd=1e-4)
        self.opt_b1 = DenseAdam(self.b1.shape, lr=lr, wd=0.0)
        self.opt_Wv = DenseAdam(self.Wv.shape, lr=lr, wd=1e-4) if self.use_swiglu else None
        self.opt_bv = DenseAdam(self.bv.shape, lr=lr, wd=0.0) if self.use_swiglu else None
        self.opt_W2 = DenseAdam(self.W2.shape, lr=lr, wd=1e-4)
        self.opt_g = DenseAdam(self.gamma.shape, lr=lr, wd=0.0)
        self.opt_G = DenseAdam(self.G.shape, lr=lr * 0.5, wd=1e-4) if self.k_concepts else None
        self.opt_Bc = DenseAdam(self.B_concept.shape, lr=lr * 0.5, wd=1e-4) if self.k_concepts else None

        self.rng = rng
        self.rows_seen = 0
        self.freq = np.zeros(self.vocab, dtype=np.float64)

    def _set_proposal(self, pr):
        q = np.power(np.maximum(pr, 1e-12), 0.75)
        q /= q.sum()
        cdf = np.cumsum(q)
        cdf[-1] = 1.0
        self.q_cdf = cdf
        self.log_q = np.log(np.maximum(q, 1e-12)).astype(np.float32)

    def refresh_proposal(self):
        tot = float(self.freq.sum())
        if tot >= 1024.0:
            pr = (self.freq + 0.5) / (tot + 0.5 * self.vocab)
            self.prior = pr
            self._set_proposal(pr)

    def adapt_concepts(self, parent_map):
        """Inherit Concept-FiLM modulation parameters cleanly across morphogenetic splits."""
        if not self.k_concepts or self.G is None:
            return
        pm = np.asarray(parent_map, dtype=np.int64)
        if not len(pm) or pm.max() >= self.k_concepts:
            return
        self.G = np.array(self.G[pm], dtype=np.float32, copy=True)
        self.B_concept = np.array(self.B_concept[pm], dtype=np.float32, copy=True)
        self.k_concepts = int(len(pm))
        self.opt_G = DenseAdam(self.G.shape, lr=self.lr * 0.5, wd=1e-4)
        self.opt_Bc = DenseAdam(self.B_concept.shape, lr=self.lr * 0.5, wd=1e-4)

    def _assemble_u(self, lags=None, traces=None, x_num=None):
        n = len(lags) if lags is not None else len(x_num)
        u = np.zeros((n, self.D_u), dtype=np.float32)
        off = 0
        d = self.d
        if self.k_lags > 0 and lags is not None:
            for lag in range(self.k_lags):
                col = lags[:, lag]
                valid = col >= 0
                if valid.any():
                    u[valid, off:off + d] = self.E[col[valid]]
                off += d
        if self.n_traces > 0 and traces is not None:
            for arr in traces:
                u[:, off:off + d] = arr
                off += d
        if self.d_num > 0 and x_num is not None:
            u[:, off:off + self.d_num] = np.asarray(x_num, dtype=np.float32) * self.num_scale
        return u

    def _forward_u(self, u, q_concept=None):
        h_pre = u @ self.W1 + self.b1
        sig = 1.0 / (1.0 + np.exp(-np.clip(h_pre, -20.0, 20.0)))
        s1 = h_pre * sig
        if self.use_swiglu and self.Wv is not None:
            zv = u @ self.Wv + self.bv
            h = s1 * zv
        else:
            zv = None
            h = s1
        use_q = (q_concept is not None and self.k_concepts > 0
                 and self.G is not None and q_concept.shape[1] == self.k_concepts)
        if use_q:
            q32 = np.asarray(q_concept, dtype=np.float32)
            g_row = q32 @ self.G
            h_mod = h * g_row
            raw = u @ self.W_lin + h_mod @ self.W2 + q32 @ self.B_concept
        else:
            q32 = g_row = None
            h_mod = h
            raw = u @ self.W_lin + h @ self.W2
        rms_inv = 1.0 / np.sqrt(np.mean(raw * raw, axis=1, keepdims=True) + np.float32(1e-5))
        normed = raw * rms_inv
        theta = normed * self.gamma[None, :]
        return theta, (h_pre, sig, s1, zv, h, h_mod, g_row, q32, rms_inv, normed)

    def lr_scale(self):
        """Smooth decay that stays responsive on 45M+ token streams while annealing late-stage variance."""
        return float(max(0.15, 1.0 / np.sqrt(1.0 + self.rows_seen / 2_000_000.0)))

    def step_batch(self, y, *, lags=None, traces=None, x_num=None, q_concept=None,
                   last_salient=None, lr_scale=None):
        """One exact or unbiased importance-sampled MLE step in float32 BLAS + CSR SpMM."""
        y_b = np.asarray(y, dtype=np.int32)
        n = len(y_b)
        if not n:
            return
        d = self.d
        scale = self.lr_scale() if lr_scale is None else float(lr_scale)
        u = self._assemble_u(lags=lags, traces=traces, x_num=x_num)
        theta, (h_pre, sig, s1, zv, h, h_mod, g_row, q32, rms_inv, normed) = self._forward_u(u, q_concept=q_concept)
        inv_n = np.float32(1.0 / n)

        sal0_off = (self.k_lags + self.n_reg_traces) * d if (self.n_sal_traces > 0 and last_salient is not None) else -1
        sal0_jac = np.float32(1.0 / float(self.sal_horizons[0])) if sal0_off >= 0 else np.float32(0.0)

        if not self.use_sampled:
            # Exact full-vocabulary softmax (all tabular datasets & small vocabularies V <= 512)
            logits = theta @ self.E.T + self.b[None, :]
            mx = logits.max(axis=1, keepdims=True)
            ex = np.exp(logits - mx)
            P = ex / np.maximum(ex.sum(axis=1, keepdims=True), np.float32(1e-30))
            P *= inv_n
            # Residual grad_logits = (1[y] - P) / n
            G_lg = -P
            G_lg[np.arange(n), y_b] += inv_n
            g_theta = G_lg @ self.E
            dE_full = G_lg.T @ theta
            db_full = G_lg.sum(axis=0)
            all_v = np.arange(self.vocab, dtype=np.int32)
            # Backprop through trunk
            d_gamma = (g_theta * normed).sum(axis=0)
            g_normed = g_theta * self.gamma[None, :]
            dot = np.mean(g_normed * normed, axis=1, keepdims=True)
            g_raw = rms_inv * (g_normed - normed * dot)
            dW_lin = u.T @ g_raw
            dW2 = h_mod.T @ g_raw
            gh_mod = g_raw @ self.W2.T
            if q32 is not None:
                dBc = q32.T @ g_raw
                dG = q32.T @ (gh_mod * h)
                gh = gh_mod * g_row
            else:
                dBc = dG = None
                gh = gh_mod
            if zv is not None:
                gzv = gh * s1
                gs1 = gh * zv
                dWv = u.T @ gzv
                dbv = gzv.sum(axis=0)
            else:
                gzv = dWv = dbv = None
                gs1 = gh
            gh_pre = gs1 * (sig * (np.float32(1.0) + h_pre * (np.float32(1.0) - sig)))
            dW1 = u.T @ gh_pre
            db1 = gh_pre.sum(axis=0)
            if self.k_lags > 0 and lags is not None:
                need_w = (sal0_off + d) if sal0_off >= 0 else (self.k_lags * d)
                g_u = g_raw @ self.W_lin[:need_w].T + gh_pre @ self.W1[:need_w].T
                if gzv is not None:
                    g_u += gzv @ self.Wv[:need_w].T
                for lag in range(self.k_lags):
                    col = lags[:, lag]
                    valid = col >= 0
                    if valid.any():
                        ids_v = col[valid]
                        inc = sparse.csr_matrix(
                            (np.ones(len(ids_v), dtype=np.float32), (ids_v, np.arange(len(ids_v), dtype=np.int32))),
                            shape=(self.vocab, len(ids_v)),
                        )
                        dE_full += inc @ g_u[valid, lag * d:(lag + 1) * d]
                if sal0_off >= 0:
                    valid_s = last_salient >= 0
                    if valid_s.any():
                        ids_s = last_salient[valid_s]
                        inc_s = sparse.csr_matrix(
                            (np.full(len(ids_s), sal0_jac, dtype=np.float32),
                             (ids_s, np.arange(len(ids_s), dtype=np.int32))),
                            shape=(self.vocab, len(ids_s)),
                        )
                        dE_full += inc_s @ g_u[valid_s, sal0_off:sal0_off + d]
            self.opt_E.update(self.E, all_v, dE_full, scale)
            self.opt_b.update(self.b, all_v, db_full, scale)
        else:
            # Exact unbiased Bengio & Senecal sampled softmax (NO -log K, NO mask -> zero bias at MLE!)
            neg_ids = np.searchsorted(self.q_cdf, self.rng.random(self.k_neg)).astype(np.int32)
            E_pos = self.E[y_b]
            E_neg = self.E[neg_ids]
            sp = np.einsum('ij,ij->i', theta, E_pos) + self.b[y_b] - self.log_q[y_b]
            sn = theta @ E_neg.T + self.b[neg_ids][None, :] - self.log_q[neg_ids][None, :]
            mx = np.maximum(sp, sn.max(axis=1))
            ep_v = np.exp(sp - mx)
            en_v = np.exp(sn - mx[:, None])
            inv_Z = 1.0 / np.maximum(ep_v + en_v.sum(axis=1), np.float32(1e-30))
            err_p = (np.float32(1.0) - ep_v * inv_Z) * inv_n
            P_n = (en_v * inv_Z[:, None]) * inv_n

            g_theta = err_p[:, None] * E_pos - P_n @ E_neg

            d_gamma = (g_theta * normed).sum(axis=0)
            g_normed = g_theta * self.gamma[None, :]
            dot = np.mean(g_normed * normed, axis=1, keepdims=True)
            g_raw = rms_inv * (g_normed - normed * dot)

            dW_lin = u.T @ g_raw
            dW2 = h_mod.T @ g_raw
            gh_mod = g_raw @ self.W2.T
            if q32 is not None:
                dBc = q32.T @ g_raw
                dG = q32.T @ (gh_mod * h)
                gh = gh_mod * g_row
            else:
                dBc = dG = None
                gh = gh_mod
            if zv is not None:
                gzv = gh * s1
                gs1 = gh * zv
                dWv = u.T @ gzv
                dbv = gzv.sum(axis=0)
            else:
                gzv = dWv = dbv = None
                gs1 = gh
            gh_pre = gs1 * (sig * (np.float32(1.0) + h_pre * (np.float32(1.0) - sig)))
            dW1 = u.T @ gh_pre
            db1 = gh_pre.sum(axis=0)

            # Fast CSR SpMM sparse reduction onto unique active symbol rows of E!
            id_parts = [y_b, neg_ids]
            gE_parts = [err_p[:, None] * theta, -(P_n.T @ theta)]
            if self.k_lags > 0 and lags is not None:
                lag_w = self.k_lags * d
                g_u = g_raw @ self.W_lin[:lag_w].T + gh_pre @ self.W1[:lag_w].T
                if gzv is not None:
                    g_u += gzv @ self.Wv[:lag_w].T
                for lag in range(self.k_lags):
                    col = lags[:, lag]
                    valid = col >= 0
                    if valid.any():
                        id_parts.append(col[valid])
                        gE_parts.append(g_u[valid, lag * d:(lag + 1) * d])
                if sal0_off >= 0:
                    valid_s = last_salient >= 0
                    if valid_s.any():
                        sl_s = slice(sal0_off, sal0_off + d)
                        g_sal = (g_raw[valid_s] @ self.W_lin[sl_s].T
                                 + gh_pre[valid_s] @ self.W1[sl_s].T)
                        if gzv is not None:
                            g_sal += gzv[valid_s] @ self.Wv[sl_s].T
                        id_parts.append(last_salient[valid_s])
                        gE_parts.append(sal0_jac * g_sal)
            all_ids = np.concatenate(id_parts)
            u_ids, inv = np.unique(all_ids, return_inverse=True)
            g_cat = np.vstack(gE_parts)
            inc = sparse.csr_matrix(
                (np.ones(len(all_ids), dtype=np.float32), (inv, np.arange(len(all_ids), dtype=np.int32))),
                shape=(len(u_ids), len(all_ids)),
            )
            dE_u = inc @ g_cat

            # Reuse inv[:n + k_neg] from all_ids so bias reduction requires zero extra np.unique!
            n_b = n + len(neg_ids)
            b_w = np.concatenate([err_p, -P_n.sum(axis=0)])
            db_all = np.bincount(inv[:n_b], weights=b_w, minlength=len(u_ids)).astype(np.float32)
            nz_b = np.flatnonzero(db_all != 0.0)

            self.opt_E.update(self.E, u_ids, dE_u, scale)
            if len(nz_b):
                self.opt_b.update(self.b, u_ids[nz_b], db_all[nz_b], scale)

        self.opt_Wlin.update(self.W_lin, dW_lin, scale)
        self.opt_W1.update(self.W1, dW1, scale)
        self.opt_b1.update(self.b1, db1, scale)
        if dWv is not None and self.opt_Wv is not None:
            self.opt_Wv.update(self.Wv, dWv, scale)
            self.opt_bv.update(self.bv, dbv, scale)
        self.opt_W2.update(self.W2, dW2, scale)
        self.opt_g.update(self.gamma, d_gamma, scale)
        if q32 is not None and dG is not None:
            self.opt_G.update(self.G, dG, scale)
            self.opt_Bc.update(self.B_concept, dBc, scale)
        self.rows_seen += n

    def step_chunk(self, y, *, lags=None, doc_starts=None, x_num=None, q_concept=None,
                   batch_size=512, epochs=1):
        """Stream a chunk of rows through mini-batch updates, recomputing causal traces over live E."""
        y_arr = np.asarray(y, dtype=np.int32)
        n = len(y_arr)
        if not n:
            return
        self.freq += np.bincount(y_arr, minlength=self.vocab)
        if self.rows_seen < 65_536 or (self.rows_seen % 500_000 < n):
            self.refresh_proposal()
        for _ in range(max(1, int(epochs))):
            traces = None
            last_sal = None
            if self.k_lags > 0 and self.n_traces > 0 and lags is not None and doc_starts is not None:
                traces = []
                if self.n_reg_traces > 0:
                    traces.extend(recompute_traces_from_lags(
                        self.E, lags[:, 0], self.salience, doc_starts, self.horizons,
                    ))
                if self.n_sal_traces > 0:
                    sal_tr, last_sal = recompute_salient_traces_from_lags(
                        self.E, lags[:, 0], self.salience, doc_starts,
                        horizons=self.sal_horizons, sal_tau=self.sal_tau,
                        eos=self.eos, return_last_id=True,
                    )
                    traces.extend(sal_tr)
            perm = self.rng.permutation(n)
            bs = max(32, min(int(batch_size), n))
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                self.step_batch(
                    y_arr[idx],
                    lags=None if lags is None else lags[idx],
                    traces=None if traces is None else [t[idx] for t in traces],
                    x_num=None if x_num is None else x_num[idx],
                    q_concept=None if q_concept is None else q_concept[idx],
                    last_salient=None if last_sal is None else last_sal[idx],
                )

    def export_reading(self, s_prior=1.0, s_graph=1.0, s_disc=0.0, concept_level=-1):
        """Return a compact, optimizer-free inference dictionary for checkpoints and fast evaluation."""
        return dict(
            vocab=int(self.vocab),
            d=int(self.d),
            eos=int(self.eos),
            k_lags=int(self.k_lags),
            horizons=tuple(int(h) for h in self.horizons),
            sal_horizons=tuple(int(h) for h in self.sal_horizons),
            sal_tau=float(self.sal_tau),
            use_swiglu=bool(self.use_swiglu),
            d_num=int(self.d_num),
            k_concepts=int(self.k_concepts),
            concept_level=int(concept_level),
            H=int(self.H),
            num_scale=float(self.num_scale),
            E=np.array(self.E, dtype=np.float32, copy=True),
            b=np.array(self.b, dtype=np.float32, copy=True),
            W_lin=np.array(self.W_lin, dtype=np.float32, copy=True),
            W1=np.array(self.W1, dtype=np.float32, copy=True),
            b1=np.array(self.b1, dtype=np.float32, copy=True),
            Wv=None if self.Wv is None else np.array(self.Wv, dtype=np.float32, copy=True),
            bv=None if self.bv is None else np.array(self.bv, dtype=np.float32, copy=True),
            W2=np.array(self.W2, dtype=np.float32, copy=True),
            gamma=np.array(self.gamma, dtype=np.float32, copy=True),
            G=None if self.G is None else np.array(self.G, dtype=np.float32, copy=True),
            B_concept=None if self.B_concept is None else np.array(self.B_concept, dtype=np.float32, copy=True),
            s_prior=float(s_prior),
            s_graph=float(s_graph),
            s_disc=float(s_disc),
        )


def compute_theta(reading, *, lags=None, traces=None, x_num=None, q_concept=None):
    """Compute discriminative natural parameters ``theta in R^{N x d}`` from an exported reading."""
    E = reading['E']
    d = int(reading['d'])
    k_lags = int(reading['k_lags'])
    n_traces = len(reading.get('horizons') or ()) + len(reading.get('sal_horizons') or ())
    d_num = int(reading.get('d_num', 0))
    D_u = (k_lags + n_traces) * d + d_num
    n = len(lags) if lags is not None else len(x_num)
    if not n:
        return np.zeros((0, d), dtype=np.float32)
    u = np.zeros((n, D_u), dtype=np.float32)
    off = 0
    if k_lags > 0 and lags is not None:
        for lag in range(k_lags):
            col = lags[:, lag]
            valid = col >= 0
            if valid.any():
                u[valid, off:off + d] = E[col[valid]]
            off += d
    if n_traces > 0 and traces is not None:
        for arr in traces:
            u[:, off:off + d] = arr
            off += d
    if d_num > 0 and x_num is not None:
        u[:, off:off + d_num] = np.asarray(x_num, dtype=np.float32) * np.float32(reading.get('num_scale', 1.0))

    h_pre = u @ reading['W1'] + reading['b1']
    sig = 1.0 / (1.0 + np.exp(-np.clip(h_pre, -20.0, 20.0)))
    h = h_pre * sig
    Wv = reading.get('Wv')
    bv = reading.get('bv')
    if Wv is not None and bv is not None:
        h = h * (u @ Wv + bv)
    G = reading.get('G')
    Bc = reading.get('B_concept')
    if q_concept is not None and G is not None and q_concept.shape[1] == G.shape[0]:
        q32 = np.asarray(q_concept, dtype=np.float32)
        h = h * (q32 @ G)
        raw = u @ reading['W_lin'] + h @ reading['W2'] + q32 @ Bc
    else:
        raw = u @ reading['W_lin'] + h @ reading['W2']
    rms_inv = 1.0 / np.sqrt(np.mean(raw * raw, axis=1, keepdims=True) + np.float32(1e-5))
    return (raw * rms_inv) * reading['gamma'][None, :]



def calibrate_fusion(base_log_fn, theta_disc, E, b_disc, y, prior, tolerance=1.0,
                     tile_width=4096, max_steps=2):
    """Single-pass vocabulary-tiled convex Newton-Fisher calibration of (s_prior, s_graph, s_disc).

    Combines ACAN's calibrated graph/conditional/perspective log-probabilities ``log p_base(v | x)``
    with the discriminative exponential-family log-likelihood ratio:
        f_0 = log pi_v
        f_1 = log p_base(v | x) - log pi_v
        f_2 = <theta_disc(x), E_v> + b_v - log pi_v

    Precomputes ``(f_1, f_2)`` ONCE when ``n * V <= 16_777_216`` (<= 64 MB per float32 buffer)
    so all Newton-Fisher steps and backtracking line searches avoid redundant graph/perspective reads.
    Returns ``((s_prior, s_graph, s_disc), fused_nll, base_nll)`` if accepted beyond the paired
    1-SE + 3/n optimism rule, else ``None``.
    """
    y = np.asarray(y, dtype=np.int64)
    n = len(y)
    if n <= 8:
        return None
    prior64 = np.maximum(np.asarray(prior, dtype=np.float64).ravel(), 1e-300)
    V = len(prior64)
    log_prior64 = np.log(prior64)
    dt = np.float32 if V > 256 else np.float64
    log_prior_dt = log_prior64.astype(dt)
    lp_sq_dt = (log_prior64 * log_prior64).astype(dt)
    th32 = np.asarray(theta_disc, dtype=np.float32)
    E32 = np.asarray(E, dtype=np.float32)
    b32 = np.asarray(b_disc, dtype=np.float32)

    # Cache (f1, f2) once across all Newton steps & line-search evaluations when memory-bounded
    cache_ok = (n * V <= 16_777_216)
    F1_cache = np.empty((n, V), dtype=dt) if cache_ok else None
    F2_cache = np.empty((n, V), dtype=dt) if cache_ok else None
    if cache_ok:
        for c0 in range(0, V, tile_width):
            c1 = min(c0 + tile_width, V)
            cols = np.arange(c0, c1, dtype=np.int64)
            lp_c = log_prior_dt[c0:c1]
            f1_t = np.asarray(base_log_fn(cols), dtype=dt)
            f1_t -= lp_c[None, :]
            F1_cache[:, c0:c1] = f1_t
            f2_t = (th32 @ E32[cols].T + b32[cols][None, :]).astype(dt, copy=False)
            f2_t -= lp_c[None, :]
            F2_cache[:, c0:c1] = f2_t

    row_arange = np.arange(n, dtype=np.int64)
    tf_fixed = None
    if cache_ok:
        tf_fixed = np.empty((n, 3), dtype=np.float64)
        tf_fixed[:, 0] = log_prior64[y]
        tf_fixed[:, 1] = F1_cache[row_arange, y].astype(np.float64)
        tf_fixed[:, 2] = F2_cache[row_arange, y].astype(np.float64)

    def _eval_and_derivs(s_vec, need_deriv=False):
        s0, s1, s2 = dt(s_vec[0]), dt(s_vec[1]), dt(s_vec[2])
        m_max = np.full(n, -np.inf, dtype=np.float64)
        z_sum = np.zeros(n, dtype=np.float64)
        target_logit = np.empty(n, dtype=np.float64)
        if need_deriv:
            ef = np.zeros((n, 3), dtype=np.float64)
            ef2 = np.zeros((n, 3, 3), dtype=np.float64)
            tf = tf_fixed if tf_fixed is not None else np.zeros((n, 3), dtype=np.float64)

        for c0 in range(0, V, tile_width):
            c1 = min(c0 + tile_width, V)
            lp_c = log_prior_dt[c0:c1]
            if cache_ok:
                f1 = F1_cache[:, c0:c1]
                f2 = F2_cache[:, c0:c1]
            else:
                cols = np.arange(c0, c1, dtype=np.int64)
                f1 = np.asarray(base_log_fn(cols), dtype=dt) - lp_c[None, :]
                f2 = (th32 @ E32[cols].T + b32[cols][None, :]).astype(dt, copy=False) - lp_c[None, :]

            # In-place tile logit construction
            lg = np.multiply(f1, s1)
            if float(s2) != 0.0:
                lg += s2 * f2
            lg += s0 * lp_c[None, :]

            in_tile = np.flatnonzero((y >= c0) & (y < c1))
            if len(in_tile):
                local_c = y[in_tile] - c0
                target_logit[in_tile] = lg[in_tile, local_c].astype(np.float64)
                if need_deriv and tf_fixed is None:
                    tf[in_tile, 0] = log_prior64[y[in_tile]]
                    tf[in_tile, 1] = f1[in_tile, local_c].astype(np.float64)
                    tf[in_tile, 2] = f2[in_tile, local_c].astype(np.float64)

            t_max = lg.max(axis=1).astype(np.float64)
            new_max = np.maximum(m_max, t_max)
            scale_old = np.where(np.isfinite(m_max), np.exp(m_max - new_max), 0.0)
            lg -= new_max.astype(dt)[:, None]
            np.exp(lg, out=lg)
            w_tile = lg  # (n, W) in dt
            w_sum = w_tile.sum(axis=1, dtype=np.float64)
            if need_deriv:
                # Vectorized BLAS/reuse moments without allocating 6 float64 copies!
                s_f0 = (w_tile @ lp_c).astype(np.float64)
                wf1 = w_tile * f1
                wf2 = w_tile * f2
                s_f1 = wf1.sum(axis=1, dtype=np.float64)
                s_f2 = wf2.sum(axis=1, dtype=np.float64)
                ef *= scale_old[:, None]
                ef[:, 0] += s_f0
                ef[:, 1] += s_f1
                ef[:, 2] += s_f2

                m00 = (w_tile @ lp_sq_dt[c0:c1]).astype(np.float64)
                m01 = (wf1 @ lp_c).astype(np.float64)
                m02 = (wf2 @ lp_c).astype(np.float64)
                m11 = (wf1 * f1).sum(axis=1, dtype=np.float64)
                m12 = (wf1 * f2).sum(axis=1, dtype=np.float64)
                m22 = (wf2 * f2).sum(axis=1, dtype=np.float64)
                ef2 *= scale_old[:, None, None]
                ef2[:, 0, 0] += m00
                ef2[:, 0, 1] += m01
                ef2[:, 1, 0] += m01
                ef2[:, 0, 2] += m02
                ef2[:, 2, 0] += m02
                ef2[:, 1, 1] += m11
                ef2[:, 1, 2] += m12
                ef2[:, 2, 1] += m12
                ef2[:, 2, 2] += m22
            z_sum = z_sum * scale_old + w_sum
            m_max = new_max

        log_z = m_max + np.log(np.maximum(z_sum, 1e-300))
        ll = target_logit - log_z
        if not need_deriv:
            return ll
        inv_z = 1.0 / np.maximum(z_sum, 1e-300)
        mean_f = ef * inv_z[:, None]
        mean_f2 = ef2 * inv_z[:, None, None]
        grad = (mean_f - tf).sum(axis=0)
        cov = mean_f2 - mean_f[:, :, None] * mean_f[:, None, :]
        hess = cov.sum(axis=0)
        return ll, grad, hess

    # Baseline (pure base graph: s = (1, 1, 0))
    ll_base = _eval_and_derivs((1.0, 1.0, 0.0), need_deriv=False)
    base_nll = float(-ll_base.mean())

    best_s = None
    best_ll = ll_base
    best_nll = base_nll
    s_cur = np.array([1.0, 0.5, 0.5], dtype=np.float64)
    for _ in range(max(1, int(max_steps))):
        ll_cur, grad, hess = _eval_and_derivs(s_cur, need_deriv=True)
        cur_nll = float(-ll_cur.mean())
        if cur_nll < best_nll:
            best_nll, best_ll, best_s = cur_nll, ll_cur, s_cur.copy()
        reg = np.eye(3, dtype=np.float64) * max(1e-4 * float(np.trace(hess)) / 3.0, 1e-6)
        try:
            delta = -np.linalg.solve(hess + reg, grad)
        except np.linalg.LinAlgError:
            break
        moved = False
        for step_sz in (1.0, 0.5, 0.25):
            cand = s_cur + step_sz * delta
            cand[0] = max(cand[0], 0.05)
            cand[1] = max(cand[1], 0.0)
            cand[2] = max(cand[2], 0.0)
            ll_c = _eval_and_derivs(cand, need_deriv=False)
            nll_c = float(-ll_c.mean())
            if nll_c < cur_nll - 1e-7:
                s_cur = cand
                moved = True
                if nll_c < best_nll:
                    best_nll, best_ll, best_s = nll_c, ll_c, s_cur.copy()
                break
        if not moved:
            break

    if best_s is None or float(best_s[2]) < 0.02:
        return None
    diff = best_ll - ll_base
    mean_gain = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    optimism = 3.0 / float(n)
    if mean_gain <= float(tolerance) * se + optimism:
        return None
    return (float(best_s[0]), float(best_s[1]), float(best_s[2])), best_nll, base_nll


class RoleMetric:
    """Compare context and outcome coordinates in the same categorical basis.

    Factor a regularized second moment once per frozen reading. Cache only
    O(d^2 + V) values. Project the small query, never a vocabulary square.
    """

    def __init__(self, basis, prior):
        n, d = basis.shape
        self.centre = (np.asarray(prior, np.float64).ravel() @ basis).astype(np.float32)
        gram = np.zeros((d, d))
        for a in range(0, n, 4096):
            block = basis[a:a + 4096].astype(np.float64)
            gram += block.T @ block
        self.transform = np.linalg.inv(np.linalg.cholesky(gram / n + 1e-6 * np.eye(d))).T.astype(np.float32)
        self.inverse_norm = np.empty(n, np.float32)
        for a in range(0, n, 4096):
            z = (basis[a:a + 4096] - self.centre) @ self.transform
            self.inverse_norm[a:a + len(z)] = 1. / np.maximum(np.linalg.norm(z, axis=1), 1e-6)

    def project(self, traces):
        rows = np.stack(traces, axis=1)
        z = (rows - self.centre) @ self.transform
        z /= np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-6)
        z[~np.any(rows, axis=-1)] = 0.
        return z @ self.transform.T

    def features(self, query, basis, cols):
        n, k, d = query.shape
        dots = query.reshape(n * k, d) @ (basis[cols] - self.centre).T
        dots *= self.inverse_norm[cols]
        np.clip(dots, 0., 1., out=dots)
        np.square(dots, out=dots)
        dots *= np.float32(np.sqrt(d))
        return dots.reshape(n, k, -1).transpose(0, 2, 1)


def role_query(reading, prior, context):
    metric = reading.get('_role_metric')
    if metric is None:
        metric = reading['_role_metric'] = RoleMetric(reading['E'], prior)
    return metric.project(context['traces'])


def role_score(reading, query, cols):
    f = reading['_role_metric'].features(query, reading['E'], cols)
    return np.einsum('ijk,k->ij', f, np.asarray(reading['role_weights'], np.float32))
