"""Unified Multi-View Tabular Next-Token Language Model ("Modello di Modelli").

Every sequence ``(w_0, ..., w_{T-1})`` of *any* length ``T`` is represented as a table with one row
per position ``t`` whose **last ``L`` columns** are the ``L^2(pi)``-orthonormal semantic vector
``Y_t = e_{w_{t+1}} in R^L`` of the next token, preceded by causal feature blocks spanning from
exact local order (``h = 1, 2, 3``), through emergent salience-gated temporal horizons
(``h = 8, 64, 256``), to the unbounded whole prefix (``h = inf``) and a causal episodic cue vector
in ``R^L``.

Each viewpoint ``m`` is learned by an ACAN tabular concept model storing extensive additive
sufficient statistics ``(C, U, Q)`` where target specialization uses **only** the ``L``-column
semantic sum ``U_k^(y) in R^L``, decoded in closed form via canonical correspondence in ``L^2(pi)``:

    P_{m,k}(v) = pi_v * max(1 + <mu_{m,k}^(y), e_v>, eps) / Z_{m,k},
    mu_{m,k}^(y) = U_{m,k}^(y) / (C_{m,k} + kappa_m).

A certainty-gated Meta-Model combines all active viewpoints according to both learned global view
reliability ``alpha_m`` and position-specific concept sample certainty ``C_{t,m} / (C_{t,m} + tau_m)``,
discovering active temporal horizons and splitting/merging concepts dynamically as text streams in.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd

from acan.concept_algebra import centre_variance
from acan.core.concepts import ConceptModel
from .tabular_text import (
    MultiViewTabularEncoder,
    WindowFeatureEncoder,
    build_canonical_semantic_space,
    token_salience_gates,
)

EPS_LINK = np.float32(0.04)


def _compute_partition_z(e_y, pi_f32, mu_f32, buf=None, max_e_norm=None):
    """Compute ``Z_k = sum_v pi_basis[v] * max(1 + <mu_k, e_v>, eps)`` in 512-column SGEMM blocks."""
    k_len = len(mu_f32)
    if k_len == 0:
        return np.ones(0, dtype=np.float64)
    if max_e_norm is not None and max_e_norm > 0.0:
        norms = np.linalg.norm(mu_f32, axis=1)
        need = np.flatnonzero(norms * float(max_e_norm) > (1.0 - float(EPS_LINK) - 1e-4))
        if len(need) == 0:
            return np.ones(k_len, dtype=np.float64)
        if len(need) < k_len:
            zk_full = np.ones(k_len, dtype=np.float64)
            zk_full[need] = _compute_partition_z(e_y, pi_f32, mu_f32[need], buf=buf, max_e_norm=None)
            return zk_full

    zk = np.empty(k_len, dtype=np.float64)
    block = 512
    v_len = len(e_y)
    if buf is None or buf.shape != (v_len, block):
        buf = np.empty((v_len, block), dtype=np.float32)
    for st in range(0, k_len, block):
        mb = mu_f32[st:st + block]
        b_len = len(mb)
        out = buf[:, :b_len]
        np.matmul(e_y, mb.T, out=out)
        out += np.float32(1.0)
        np.maximum(out, EPS_LINK, out=out)
        zk[st:st + b_len] = (pi_f32 @ out).astype(np.float64)
    return np.maximum(zk, 1e-12)


def _draw_token(probabilities, temperature=0.0, seed=0, rng=None):
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    probs = np.maximum(probs, 0.0)
    total = float(probs.sum())
    if total <= 0.0 or not np.isfinite(total):
        probs = np.full(len(probs), 1.0 / max(len(probs), 1), dtype=np.float64)
    else:
        probs /= total
    temp = float(temperature or 0.0)
    if temp <= 1e-6:
        return int(np.argmax(probs))
    if temp != 1.0:
        log_p = np.log(np.maximum(probs, 1e-300)) / temp
        log_p -= log_p.max()
        probs = np.exp(log_p)
        probs /= probs.sum()
    gen = np.random.default_rng(int(seed)) if rng is None else rng
    return int(gen.choice(len(probs), p=probs))


class _ReportHolder:
    """Lightweight compatibility holder so ``model.model.report`` exists and clears cleanly."""

    def __init__(self):
        self.report = None


class _MultiViewCursor:
    """``O(1)`` per-token causal streaming cursor over all active viewpoints and the Meta-Model."""

    def __init__(self, model, ids=()):
        self.model = model
        self.engine = model._engine
        self.encoder = self.engine.encoder
        self.state = self.encoder.initial_state()
        self.ids = []
        self.snap = None
        for token in ids:
            self.observe(int(token), remember=True)

    def observe(self, token, remember=True):
        token = int(token)
        if not remember and self.encoder.episodic:
            saved_mem2 = {k: [v[0], v[1].copy(), dict(v[2]) if len(v) > 2 else {}] for k, v in self.state['mem2'].items()}
            saved_mem1 = {k: [v[0], v[1].copy(), dict(v[2]) if len(v) > 2 else {}] for k, v in self.state['mem1'].items()}
            snap, next_state = self.encoder.step_views(self.state, token)
            if token != self.encoder.eos:
                next_state['mem2'] = saved_mem2
                next_state['mem1'] = saved_mem1
        else:
            snap, next_state = self.encoder.step_views(self.state, token)
        self.snap = snap
        self.state = next_state
        self.ids.append(token)

    def distribution(self):
        if self.snap is None:
            return self.engine.pi.copy()
        return self.engine.distribution_from_snap(self.snap, temperature=self.model.decode_temperature)


class _TabularCursor:
    """Streaming cursor for the explicit ``WindowFeatureEncoder`` tabular baseline."""

    def __init__(self, model, ids=()):
        self.model = model
        self.encoder = model.encoder
        self.state = self.encoder.initial_state()
        self.ids = []
        self.row = None
        for token in ids:
            self._step(token)

    def _step(self, token):
        self.row, self.state = self.encoder.step(self.state, int(token))
        self.ids.append(int(token))

    def distribution(self):
        if self.row is None:
            return np.full(int(self.encoder.vocabulary), 1.0 / max(int(self.encoder.vocabulary), 1))
        return np.asarray(self.model.probabilities(self.row)[0]).reshape(-1)

    def observe(self, token, remember=False):
        self._step(token)


class _MultiViewTabularEngine:
    """Core multi-view tabular concept learner + certainty-gated Meta-Model."""

    CANDIDATE_EMA = (8, 64, 256)

    def __init__(self, vocabulary, embed_dim=64, max_concepts=4096, eos=0, seed=42,
                 embeddings=None, auto_dim=True):
        self.vocabulary = int(vocabulary)
        self.eos = int(eos)
        self.seed = int(seed)
        self.max_concepts = max(8, int(max_concepts))
        self.requested_dim = max(4, int(embed_dim))
        self.auto_dim = bool(auto_dim)
        self.initial_embeddings = None if embeddings is None else np.asarray(embeddings, np.float32)

        self.encoder = None
        self.token_counts = np.zeros(self.vocabulary, dtype=np.float64)
        self.pi = np.full(self.vocabulary, 1.0 / max(self.vocabulary, 1), dtype=np.float64)
        self.pi_f32 = self.pi.astype(np.float32)
        self.pi_basis = self.pi.copy()
        self.pi_basis_f32 = self.pi_f32.copy()
        self.max_e_norm = 0.0

        # Local counted views: order 1, 2, 3 -> dict(keys, C, U, Mu32, Zk, active, kappa, tau, min_count, cap)
        self.local_views = {}
        # Continuous multi-scale views: 'ema_8', 'ema_64', 'ema_256', 'global' -> dict(...)
        self.cont_views = {}
        self.episodic_active = False

        # Meta-Model reliability weights over ordered view slots:
        # ['local_1', 'local_2', 'local_3', 'ema_8', 'ema_64', 'ema_256', 'global', 'episodic', 'unigram']
        self.slot_names = ['local_1', 'local_2', 'local_3', 'ema_8', 'ema_64', 'ema_256', 'global', 'episodic', 'unigram']
        self.alpha = np.array([0.30, 0.20, 0.10, 0.06, 0.05, 0.03, 0.05, 0.20, 0.01], dtype=np.float64)
        self.mean_shares = np.zeros(len(self.slot_names), dtype=np.float64)
        self.mean_shares[0] = 1.0

        self.tokens_seen = 0
        self.steps_seen = 0
        self.doc_p90 = 0.0
        self.races = []
        self._cal_cache = []
        self._cal_batch_key = None
        self._cal_batch_cached = None
        self._buf = None

    def _effective_dim(self):
        if self.initial_embeddings is not None:
            return min(int(self.initial_embeddings.shape[1]), self.vocabulary - 1)
        if self.auto_dim and self.vocabulary >= 4096 and self.requested_dim <= 64:
            return min(192, max(self.requested_dim, min(192, self.vocabulary // 160)))
        return max(4, min(self.requested_dim, self.vocabulary - 1))

    def _lift_supplied_embeddings(self, raw_emb, counts):
        """Lift caller-supplied embeddings into an exact ``L^2(pi)``-orthonormal basis preserving column span."""
        V = self.vocabulary
        pi = (counts + 0.5) / max(float(counts.sum()) + 0.5 * V, 1.0)
        raw = np.asarray(raw_emb, np.float64)
        L = min(raw.shape[1], V - 1)
        raw = raw[:, :L].copy()
        rng = np.random.default_rng(self.seed + 17)
        row_norms = np.linalg.norm(raw, axis=1)
        zero_rows = row_norms < 1e-8
        if zero_rows.any():
            scale = max(float(np.median(row_norms[~zero_rows])) if (~zero_rows).any() else 1.0, 1e-3)
            raw[zero_rows] = rng.standard_normal((int(zero_rows.sum()), L)) * (0.15 * scale)
        raw -= (pi[:, None] * raw).sum(0, keepdims=True)
        sqrt_pi = np.sqrt(pi)
        qw, _ = np.linalg.qr(sqrt_pi[:, None] * raw)
        e_y = (qw[:, :L] / sqrt_pi[:, None]).astype(np.float32)

        d_x = min(48, L)
        nx = np.linalg.norm(raw[:, :d_x], axis=1, keepdims=True)
        med = max(float(np.median(nx)), 1e-6)
        ex_b = raw[:, :d_x] / np.maximum(nx, 1e-6) * np.tanh(nx / med)
        ex_mu = (pi[:, None] * ex_b).sum(0, keepdims=True)
        ex_std = np.sqrt((pi[:, None] * (ex_b - ex_mu) ** 2).sum(0, keepdims=True) + 1e-6)
        e_x = ((ex_b - ex_mu) / ex_std).astype(np.float32)
        return dict(
            target_embeddings=e_y,
            context_embeddings=e_x,
            counts=counts,
            pi=pi,
            salience=token_salience_gates(pi, eos=self.eos),
        )

    def _initialize_space(self, sequences):
        flat = np.concatenate([np.asarray(s, np.int64).reshape(-1) for s in sequences if len(s)])
        L = self._effective_dim()
        if self.initial_embeddings is not None:
            counts = np.bincount(flat[(flat >= 0) & (flat < self.vocabulary)], minlength=self.vocabulary).astype(np.float64)
            space = self._lift_supplied_embeddings(self.initial_embeddings, counts)
        else:
            space = build_canonical_semantic_space(
                flat, self.vocabulary, embed_dim=L, context_dim=min(48, L), eos=self.eos, seed=self.seed,
            )
        self.pi_basis = np.asarray(space['pi'], dtype=np.float64).copy()
        self.pi_basis_f32 = self.pi_basis.astype(np.float32)
        self.encoder = MultiViewTabularEncoder(
            self.vocabulary,
            target_embeddings=space['target_embeddings'],
            context_embeddings=space['context_embeddings'],
            salience=space['salience'],
            ema_horizons=self.CANDIDATE_EMA,
            max_local_order=3,
            anchor_dim=min(24, space['context_embeddings'].shape[1]),
            eos=self.eos,
            episodic=True,
        )
        self.max_e_norm = float(np.linalg.norm(self.encoder.target_embeddings, axis=1).max())
        L_act = self.encoder.target_dim
        base_cap = max(64, self.max_concepts)
        self.local_views = {
            1: dict(keys=np.empty(0, np.int64), C=np.empty(0, np.float64), U=np.zeros((0, L_act), np.float64),
                    Mu32=np.zeros((0, L_act), np.float32), Zk=np.empty(0, np.float64),
                    active=True, kappa=3.5, tau=2.0, min_count=1,
                    cap=max(self.vocabulary, base_cap * 4, 16384)),
            2: dict(keys=np.empty(0, np.int64), C=np.empty(0, np.float64), U=np.zeros((0, L_act), np.float64),
                    Mu32=np.zeros((0, L_act), np.float32), Zk=np.empty(0, np.float64),
                    active=False, kappa=3.0, tau=5.0, min_count=2,
                    cap=max(base_cap * 8, 32768)),
            3: dict(keys=np.empty(0, np.int64), C=np.empty(0, np.float64), U=np.zeros((0, L_act), np.float64),
                    Mu32=np.zeros((0, L_act), np.float32), Zk=np.empty(0, np.float64),
                    active=False, kappa=3.0, tau=6.0, min_count=3,
                    cap=max(base_cap * 4, 16384)),
        }
        for name in ('ema_8', 'ema_64', 'ema_256', 'global'):
            self.cont_views[name] = dict(active=False, mod=None)

    def _ensure_buf(self):
        if self._buf is None or self._buf.shape != (self.vocabulary, 512):
            self._buf = np.empty((self.vocabulary, 512), dtype=np.float32)
        return self._buf

    def _update_unigram(self, sequences):
        for seq in sequences:
            arr = np.asarray(seq, np.int64).reshape(-1)
            valid = arr[(arr >= 0) & (arr < self.vocabulary)]
            if len(valid):
                self.token_counts += np.bincount(valid, minlength=self.vocabulary).astype(np.float64)
        tot = float(self.token_counts.sum())
        self.pi = (self.token_counts + 0.5) / max(tot + 0.5 * self.vocabulary, 1.0)
        self.pi_f32 = self.pi.astype(np.float32)

    def _encode_batch(self, sequences, progress=None, include_targets=True, limit=None):
        k_lists = [[], [], []]
        ema_lists = {h: [] for h in self.CANDIDATE_EMA}
        glob_list, ep_mu_list, ep_sup_list, y_list, tok_list = [], [], [], [], []
        ep_hit_list, ep_cnt_list, ep_kap_list = [], [], []
        doc_lens = []
        wanted = sum(max(len(s) - 1, 0) for s in sequences)
        done = 0
        e_y = self.encoder.target_embeddings
        for idx, seq in enumerate(sequences):
            ids = np.asarray(seq, np.int64).reshape(-1)
            if len(ids) < 2:
                continue
            doc_lens.append(len(ids))
            views = self.encoder.extract_views(ids)
            if limit is not None and (len(ids) - 1) > int(limit):
                pos = np.unique(np.linspace(1, len(ids) - 1, int(limit)).round().astype(np.int64))
                src_pos = pos - 1
                nxt = ids[pos]
            else:
                src_pos = slice(0, len(ids) - 1)
                nxt = ids[1:]
            n = len(nxt)
            if n == 0:
                continue
            for order_i in range(3):
                k_lists[order_i].append(views['local_keys'][order_i][src_pos])
            for h in self.CANDIDATE_EMA:
                ema_lists[h].append(views['ema_views'][h][src_pos])
            glob_list.append(views['global_x'][src_pos])
            ep_mu_list.append(views['ep_mu'][src_pos])
            ep_sup_list.append(views['ep_support'][src_pos])
            ep_hit_list.append(views['ep_hit'][src_pos])
            ep_cnt_list.append(views['ep_count'][src_pos])
            ep_kap_list.append(views['ep_kappa'][src_pos])
            if include_targets:
                y_list.append(e_y[nxt])
            tok_list.append(nxt)
            done += n
            if progress is not None and (idx % 32 == 0 or done >= wanted):
                progress(dict(phase='rows', rows=min(done, wanted), total=wanted))

        if not tok_list:
            return None
        p90 = float(np.percentile(doc_lens, 90)) if doc_lens else 0.0
        out = dict(
            local_keys=[np.concatenate(lst) for lst in k_lists],
            ema={h: np.vstack(ema_lists[h]) for h in self.CANDIDATE_EMA},
            global_x=np.vstack(glob_list),
            ep_mu=np.vstack(ep_mu_list),
            ep_support=np.concatenate(ep_sup_list),
            ep_hit=np.concatenate(ep_hit_list),
            ep_count=np.concatenate(ep_cnt_list),
            ep_kappa=np.concatenate(ep_kap_list),
            tok=np.concatenate(tok_list),
            doc_p90=p90,
        )
        if include_targets:
            out['Y'] = np.vstack(y_list)
        return out

    def prepare_eval_batch(self, sequences, limit=None):
        """Pre-encode validation/calibration sequences once into a fixed evaluation batch."""
        if self.encoder is None or not sequences:
            return None
        return self._encode_batch(sequences, include_targets=False, limit=limit)

    def _accumulate_counted_view(self, order, keys_new, y_new):
        view = self.local_views[order]
        valid = keys_new >= 0
        if not valid.any():
            return 0
        kv = keys_new[valid]
        yv = y_new[valid]
        ord_i = np.argsort(kv, kind='stable')
        ks = kv[ord_i]
        ui = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        uk = ks[ui]
        uc = np.diff(np.r_[ui, len(ks)]).astype(np.float64)
        u_add = np.zeros((len(uk), self.encoder.target_dim), dtype=np.float64)
        pos_self = np.searchsorted(uk, kv)
        np.add.at(u_add, pos_self, yv)

        if len(view['keys']) == 0:
            m_keys, m_c, m_u = uk, uc, u_add
            changed_mask = np.ones(len(m_keys), dtype=bool)
            old_z = np.ones(len(m_keys), dtype=np.float64)
        else:
            all_k = np.concatenate([view['keys'], uk])
            all_c = np.concatenate([view['C'], uc])
            all_u = np.vstack([view['U'], u_add])
            perm = np.argsort(all_k, kind='stable')
            sk = all_k[perm]
            sc = all_c[perm]
            su = all_u[perm]
            u_idx = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1]])
            m_keys = sk[u_idx]
            m_c = np.add.reduceat(sc, u_idx)
            m_u = np.add.reduceat(su, u_idx, axis=0)
            pos_old = np.searchsorted(view['keys'], m_keys)
            in_old = (pos_old < len(view['keys'])) & (view['keys'][np.minimum(pos_old, max(len(view['keys']) - 1, 0))] == m_keys)
            old_z = np.ones(len(m_keys), dtype=np.float64)
            if in_old.any():
                old_z[in_old] = view['Zk'][pos_old[in_old]]
            pos_new = np.searchsorted(uk, m_keys)
            in_new = (pos_new < len(uk)) & (uk[np.minimum(pos_new, max(len(uk) - 1, 0))] == m_keys)
            changed_mask = in_new | (~in_old)

        min_c = 1.0 if (order == 1 and len(m_keys) <= view['cap']) else float(view['min_count'])
        keep = m_c >= min_c
        if not keep.any() and order == 1:
            keep = m_c >= 1.0
        m_keys, m_c, m_u, old_z, changed_mask = m_keys[keep], m_c[keep], m_u[keep], old_z[keep], changed_mask[keep]

        if len(m_keys) > view['cap']:
            top = np.argsort(-m_c, kind='stable')[:view['cap']]
            top.sort()
            m_keys, m_c, m_u, old_z, changed_mask = m_keys[top], m_c[top], m_u[top], old_z[top], changed_mask[top]

        mu32 = (m_u / (m_c[:, None] + view['kappa'])).astype(np.float32)
        if changed_mask.all():
            zk = _compute_partition_z(
                self.encoder.target_embeddings, self.pi_basis_f32, mu32,
                buf=self._ensure_buf(), max_e_norm=self.max_e_norm,
            )
        else:
            zk = old_z.copy()
            idx_ch = np.flatnonzero(changed_mask)
            if len(idx_ch):
                zk[idx_ch] = _compute_partition_z(
                    self.encoder.target_embeddings, self.pi_basis_f32, mu32[idx_ch],
                    buf=self._ensure_buf(), max_e_norm=self.max_e_norm,
                )

        prev_k = len(view['keys'])
        view['keys'] = m_keys
        view['C'] = m_c
        view['U'] = m_u
        view['Mu32'] = mu32
        view['Zk'] = zk
        return len(m_keys) - prev_k

    def _finalize_cont_mod(self, mod):
        dx = mod['dx']
        g_cur, v_cur = centre_variance(mod['C'][:, None], mod['Uz'], mod['Qz'], mod['p_v'][None, :], 1.0, np)
        v_cur = np.maximum(v_cur, 0.05 * mod['p_v'][None, :])
        mod['g'] = g_cur
        mod['v'] = v_cur
        px = np.full((1, dx), 1.0 / dx, np.float64)
        gx, vx = centre_variance(mod['C'][:, None], mod['Ux'], mod['Qx'], px, 1.0, np)
        mod['gx'] = gx
        mod['vx'] = np.maximum(vx, 0.05 * px)
        mod['Mu32'] = (mod['Uy'] / (mod['C'][:, None] + 8.0)).astype(np.float32)
        mod['Zk'] = _compute_partition_z(
            self.encoder.target_embeddings, self.pi_basis_f32, mod['Mu32'],
            buf=self._ensure_buf(), max_e_norm=self.max_e_norm,
        )
        return mod

    def _eval_mod_batch(self, mod, x_q, tok_q, topk=8):
        if mod is None or len(mod['C']) == 0:
            return self.pi[tok_q].copy(), np.zeros(len(tok_q), dtype=np.float64)
        xn = ((x_q - mod['mx']) / mod['sx']) * np.float32(1.0 / math.sqrt(mod['dx']))
        iv = (1.0 / mod['vx']).astype(np.float32)
        gi = (mod['gx'] * iv).astype(np.float32)
        ck = (-0.5 * (mod['gx'] ** 2 / mod['vx'] + np.log(mod['vx'])).sum(1)
              + np.log(np.maximum(mod['C'] / max(mod['C'].sum(), 1e-12), 1e-30))).astype(np.float32)
        lg = -0.5 * ((xn * xn) @ iv.T) + (xn @ gi.T) + ck[None, :]
        k_use = min(topk, lg.shape[1])
        if k_use < lg.shape[1]:
            idx = np.argpartition(-lg, kth=k_use - 1, axis=1)[:, :k_use]
            lgt = np.take_along_axis(lg, idx, axis=1)
        else:
            idx = np.broadcast_to(np.arange(k_use, dtype=np.int64)[None, :], lg.shape)
            lgt = lg.copy()
        lgt -= lgt.max(1, keepdims=True)
        tt = np.exp(lgt).astype(np.float64)
        tt /= tt.sum(1, keepdims=True)
        e_y = self.encoder.target_embeddings
        dots = (mod['Mu32'][idx] * e_y[tok_q][:, None, :]).sum(2) + np.float32(1.0)
        lk = np.maximum(dots, EPS_LINK).astype(np.float64)
        p = (tt * (self.pi_basis[tok_q][:, None] * lk / mod['Zk'][idx])).sum(1)
        eff_c = (tt * mod['C'][idx]).sum(1)
        return p, eff_c

    def _accumulate_cont_view(self, name, X, Y, seed_offset=0, cal_x=None, cal_tok=None):
        entry = self.cont_views[name]
        mod = entry['mod']
        L = self.encoder.target_dim
        dx = X.shape[1]
        k_cap = min(384, max(32, self.max_concepts // 8))
        rng = np.random.default_rng(self.seed + 313 * (seed_offset + 1) + self.steps_seen)
        events = {'split': 0, 'merged': 0}

        if mod is None:
            k_init = min(k_cap, max(8, min(128, len(X) // 128)))
            if len(X) < k_init:
                k_init = max(2, len(X) // 2)
            mx = X.mean(0, dtype=np.float64).astype(np.float32)
            sx = np.maximum(X.std(0, dtype=np.float64), 1e-5).astype(np.float32)
            xn = ((X - mx) / sx) * np.float32(1.0 / math.sqrt(dx))
            yr = np.tanh(Y * np.float32(0.25)) * np.float32(1.0 / math.sqrt(L))
            z_all = np.hstack([xn, yr])
            p_v = np.r_[np.full(dx, 1.0 / dx, np.float64), np.full(L, 0.06 / L, np.float64)]

            sub_n = min(16384, len(z_all))
            zs = z_all[rng.choice(len(z_all), size=sub_n, replace=False)]
            zs2 = zs * zs
            init_idx = rng.choice(len(zs), size=min(k_init, len(zs)), replace=False)
            k_cur = len(init_idx)
            c_em = np.full(k_cur, len(zs) / max(k_cur, 1), np.float64)
            u_em = zs[init_idx].astype(np.float64) * c_em[:, None]
            q_em = (zs2[init_idx].astype(np.float64) + 0.25 * p_v[None, :]) * c_em[:, None]
            for _ in range(3):
                g, v = centre_variance(c_em[:, None], u_em, q_em, p_v[None, :], 1.0, np)
                v = np.maximum(v, 0.05 * p_v[None, :])
                iv = (1.0 / v).astype(np.float32)
                gi = (g * iv).astype(np.float32)
                ck = (-0.5 * (g * g / v + np.log(v)).sum(1) + np.log(np.maximum(c_em / max(c_em.sum(), 1e-12), 1e-30))).astype(np.float32)
                lg = -0.5 * (zs2 @ iv.T) + (zs @ gi.T) + ck[None, :]
                lg -= lg.max(1, keepdims=True)
                tb = np.exp(lg)
                tb /= tb.sum(1, keepdims=True)
                c_em = tb.sum(0, dtype=np.float64)
                u_em = (tb.T @ zs).astype(np.float64)
                q_em = (tb.T @ zs2).astype(np.float64)
            g, v = centre_variance(c_em[:, None], u_em, q_em, p_v[None, :], 1.0, np)
            v = np.maximum(v, 0.05 * p_v[None, :])
            mod = dict(
                mx=mx, sx=sx, dx=dx, p_v=p_v, g=g, v=v,
                C=np.zeros(k_cur, np.float64),
                Ux=np.zeros((k_cur, dx), np.float64),
                Qx=np.zeros((k_cur, dx), np.float64),
                Uy=np.zeros((k_cur, L), np.float64),
                Uz=np.zeros((k_cur, dx + L), np.float64),
                Qz=np.zeros((k_cur, dx + L), np.float64),
            )
            was_fresh = True
        else:
            xn = ((X - mod['mx']) / mod['sx']) * np.float32(1.0 / math.sqrt(dx))
            yr = np.tanh(Y * np.float32(0.25)) * np.float32(1.0 / math.sqrt(L))
            z_all = np.hstack([xn, yr])
            mod = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in mod.items()}
            was_fresh = False

        # Exact additive sufficient-statistics accumulation over the entire chunk
        iv = (1.0 / mod['v']).astype(np.float32)
        gi = (mod['g'] * iv).astype(np.float32)
        mass_prior = (mod['C'] + 1.0) / max(float(mod['C'].sum()) + len(mod['C']), 1.0)
        ck = (-0.5 * (mod['g'] ** 2 / mod['v'] + np.log(mod['v'])).sum(1) + np.log(np.maximum(mass_prior, 1e-30))).astype(np.float32)

        best_k = np.empty(len(z_all), dtype=np.int32)
        for st in range(0, len(z_all), 32768):
            zb = z_all[st:st + 32768]
            zb2 = zb * zb
            xb = xn[st:st + 32768]
            yb = Y[st:st + 32768]
            lg = -0.5 * (zb2 @ iv.T) + (zb @ gi.T) + ck[None, :]
            best_k[st:st + len(zb)] = np.argmax(lg, axis=1)
            lg -= lg.max(1, keepdims=True)
            tb = np.exp(lg)
            tb /= tb.sum(1, keepdims=True)
            mod['C'] += tb.sum(0, dtype=np.float64)
            mod['Ux'] += (tb.T @ xb).astype(np.float64)
            mod['Qx'] += (tb.T @ (xb * xb)).astype(np.float64)
            mod['Uy'] += (tb.T @ yb).astype(np.float64)
            mod['Uz'] += (tb.T @ zb).astype(np.float64)
            mod['Qz'] += (tb.T @ zb2).astype(np.float64)

        # Prune dead concepts (C <= 0.5) while mapping best_k indices cleanly
        alive = mod['C'] > 0.5
        if alive.sum() >= 2 and not alive.all():
            remap = np.full(len(alive), -1, dtype=np.int32)
            remap[alive] = np.arange(int(alive.sum()), dtype=np.int32)
            best_k = remap[best_k]
            for key in ('C', 'Ux', 'Qx', 'Uy', 'Uz', 'Qz'):
                mod[key] = mod[key][alive]

        mod_base = self._finalize_cont_mod({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in mod.items()})
        if was_fresh or len(mod['C']) < 6:
            entry['mod'] = mod_base
            return events

        # Candidate morphogenesis: 1) Merge truly redundant twins, 2) Data-driven split on real empirical sub-clusters
        cand_mod = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in mod.items()}
        mu_tmp = cand_mod['Uy'] / (cand_mod['C'][:, None] + 8.0)
        mu_nrm = mu_tmp / np.maximum(np.linalg.norm(mu_tmp, axis=1, keepdims=True), 1e-8)
        gx_tmp = cand_mod['Ux'] / np.maximum(cand_mod['C'][:, None], 1.0)
        gx_nrm = gx_tmp / np.maximum(np.linalg.norm(gx_tmp, axis=1, keepdims=True), 1e-8)
        sim = (mu_nrm @ mu_nrm.T) * 0.65 + (gx_nrm @ gx_nrm.T) * 0.35
        np.fill_diagonal(sim, -1.0)
        keep_m = np.ones(len(cand_mod['C']), dtype=bool)
        merged_count = 0
        for i in range(len(cand_mod['C'])):
            if not keep_m[i]:
                continue
            j = int(np.argmax(sim[i]))
            if keep_m[j] and sim[i, j] > 0.992:
                for key in ('C', 'Ux', 'Qx', 'Uy', 'Uz', 'Qz'):
                    cand_mod[key][i] += cand_mod[key][j]
                best_k[best_k == j] = i
                keep_m[j] = False
                merged_count += 1
        if not keep_m.all():
            remap = np.full(len(keep_m), -1, dtype=np.int32)
            remap[keep_m] = np.arange(int(keep_m.sum()), dtype=np.int32)
            valid_bk = best_k >= 0
            best_k[valid_bk] = remap[best_k[valid_bk]]
            for key in ('C', 'Ux', 'Qx', 'Uy', 'Uz', 'Qz'):
                cand_mod[key] = cand_mod[key][keep_m]

        g_cur, v_cur = centre_variance(cand_mod['C'][:, None], cand_mod['Uz'], cand_mod['Qz'], cand_mod['p_v'][None, :], 1.0, np)
        v_cur = np.maximum(v_cur, 0.05 * cand_mod['p_v'][None, :])
        mean_c = max(float(cand_mod['C'].mean()), 1.0)
        var_score = v_cur.sum(1)
        med_v = float(np.median(var_score))
        room = k_cap - len(cand_mod['C'])
        split_count = 0

        if room > 0 and len(X) >= 512:
            cand_idx = np.flatnonzero((cand_mod['C'] > 2.4 * mean_c) & (var_score >= 1.2 * med_v))
            if len(cand_idx) > 0:
                cand_idx = cand_idx[np.argsort(-(cand_mod['C'][cand_idx] * var_score[cand_idx]))[:min(room, 2)]]
                new_c, new_ux, new_qx, new_uy, new_uz, new_qz = [], [], [], [], [], []
                for idx_s in cand_idx:
                    rows_k = np.flatnonzero(best_k == idx_s)
                    if len(rows_k) < 32:
                        continue
                    axis = int(np.argmax(v_cur[idx_s, :dx]))
                    proj = xn[rows_k, axis]
                    med_p = float(np.median(proj))
                    m_pos = proj > med_p
                    if int(m_pos.sum()) < 12 or int((~m_pos).sum()) < 12:
                        continue
                    r_pos, r_neg = rows_k[m_pos], rows_k[~m_pos]
                    y_pos = Y[r_pos].mean(0, dtype=np.float64)
                    y_neg = Y[r_neg].mean(0, dtype=np.float64)
                    ny_p = max(float(np.linalg.norm(y_pos)), 1e-8)
                    ny_n = max(float(np.linalg.norm(y_neg)), 1e-8)
                    # Only split when the two empirical halves predict genuinely distinct next-token directions!
                    if float(np.dot(y_pos, y_neg) / (ny_p * ny_n)) > 0.96 or float(np.linalg.norm(y_pos - y_neg)) < 0.05:
                        continue

                    f_pos = float(len(r_pos)) / float(len(rows_k))
                    f_neg = 1.0 - f_pos
                    c_tot = float(cand_mod['C'][idx_s])
                    c_p, c_n = c_tot * f_pos, c_tot * f_neg

                    dx_emp = xn[r_pos].mean(0, dtype=np.float64) - xn[r_neg].mean(0, dtype=np.float64)
                    dy_emp = y_pos - y_neg
                    dz_emp = z_all[r_pos].mean(0, dtype=np.float64) - z_all[r_neg].mean(0, dtype=np.float64)

                    mx_p = cand_mod['Ux'][idx_s] / max(c_tot, 1.0)
                    my_p = cand_mod['Uy'][idx_s] / max(c_tot, 1.0)
                    mz_p = cand_mod['Uz'][idx_s] / max(c_tot, 1.0)
                    vx_p = np.maximum(cand_mod['Qx'][idx_s] / max(c_tot, 1.0) - mx_p ** 2, 1e-5)
                    vz_p = np.maximum(cand_mod['Qz'][idx_s] / max(c_tot, 1.0) - mz_p ** 2, 1e-5)

                    # Exact mass & first-moment conservation: Ux_pos + Ux_neg == Ux_parent, Uy_pos + Uy_neg == Uy_parent
                    mu_x1 = mx_p + f_neg * dx_emp
                    mu_x2 = mx_p - f_pos * dx_emp
                    mu_y1 = my_p + f_neg * dy_emp
                    mu_y2 = my_p - f_pos * dy_emp
                    mu_z1 = mz_p + f_neg * dz_emp
                    mu_z2 = mz_p - f_pos * dz_emp

                    vx_sub = np.maximum(vx_p - f_pos * f_neg * (dx_emp ** 2), 0.25 * vx_p)
                    vz_sub = np.maximum(vz_p - f_pos * f_neg * (dz_emp ** 2), 0.25 * vz_p)

                    cand_mod['C'][idx_s] = c_p
                    cand_mod['Ux'][idx_s] = c_p * mu_x1
                    cand_mod['Qx'][idx_s] = c_p * (vx_sub + mu_x1 ** 2)
                    cand_mod['Uy'][idx_s] = c_p * mu_y1
                    cand_mod['Uz'][idx_s] = c_p * mu_z1
                    cand_mod['Qz'][idx_s] = c_p * (vz_sub + mu_z1 ** 2)

                    new_c.append(c_n)
                    new_ux.append(c_n * mu_x2)
                    new_qx.append(c_n * (vx_sub + mu_x2 ** 2))
                    new_uy.append(c_n * mu_y2)
                    new_uz.append(c_n * mu_z2)
                    new_qz.append(c_n * (vz_sub + mu_z2 ** 2))
                    split_count += 1

                if split_count > 0:
                    cand_mod['C'] = np.concatenate([cand_mod['C'], np.asarray(new_c)])
                    cand_mod['Ux'] = np.vstack([cand_mod['Ux'], np.vstack(new_ux)])
                    cand_mod['Qx'] = np.vstack([cand_mod['Qx'], np.vstack(new_qx)])
                    cand_mod['Uy'] = np.vstack([cand_mod['Uy'], np.vstack(new_uy)])
                    cand_mod['Uz'] = np.vstack([cand_mod['Uz'], np.vstack(new_uz)])
                    cand_mod['Qz'] = np.vstack([cand_mod['Qz'], np.vstack(new_qz)])

        if merged_count == 0 and split_count == 0:
            entry['mod'] = mod_base
            return events

        cand_mod = self._finalize_cont_mod(cand_mod)
        # Held-out validation gate: accept structural split/merge only when held-out single-view NLL strictly improves!
        if cal_x is not None and cal_tok is not None and len(cal_tok) >= 16:
            p_base, c_base = self._eval_mod_batch(mod_base, cal_x, cal_tok)
            g_base = c_base / (c_base + 4.0)
            nll_base = float(-np.log(np.maximum(0.85 * g_base * p_base + (1.0 - 0.85 * g_base) * self.pi[cal_tok], 1e-300)).mean())

            p_cand, c_cand = self._eval_mod_batch(cand_mod, cal_x, cal_tok)
            g_cand = c_cand / (c_cand + 4.0)
            nll_cand = float(-np.log(np.maximum(0.85 * g_cand * p_cand + (1.0 - 0.85 * g_cand) * self.pi[cal_tok], 1e-300)).mean())
            if nll_cand >= nll_base - 5e-4:
                entry['mod'] = mod_base
                return events

        entry['mod'] = cand_mod
        events['merged'] = merged_count
        events['split'] = split_count
        return events

    def _eval_counted_batch(self, order, keys_q, tok_q):
        view = self.local_views[order]
        n = len(tok_q)
        p = self.pi[tok_q].copy()
        c_hit = np.zeros(n, dtype=np.float64)
        if not view['active'] or len(view['keys']) == 0:
            return p, c_hit
        valid = keys_q >= 0
        pos = np.searchsorted(view['keys'], np.maximum(keys_q, 0))
        idx_c = np.minimum(pos, len(view['keys']) - 1)
        matched = valid & (view['keys'][idx_c] == keys_q)
        mi = np.flatnonzero(matched)
        if len(mi) > 0:
            ki = idx_c[mi]
            e_y = self.encoder.target_embeddings
            dots = (view['Mu32'][ki] * e_y[tok_q[mi]]).sum(1) + np.float32(1.0)
            lk = np.maximum(dots, EPS_LINK).astype(np.float64)
            p[mi] = self.pi_basis[tok_q[mi]] * lk / view['Zk'][ki]
            c_hit[mi] = view['C'][ki]
        return p, c_hit

    def _eval_cont_batch(self, name, x_q, tok_q, topk=8):
        entry = self.cont_views[name]
        if not entry['active']:
            return self.pi[tok_q].copy(), np.zeros(len(tok_q), dtype=np.float64)
        return self._eval_mod_batch(entry['mod'], x_q, tok_q, topk=topk)

    def _eval_episodic_batch(self, batch):
        tok_q = batch['tok']
        ep_sup = batch['ep_support']
        p = self.pi[tok_q].copy()
        if not self.episodic_active:
            return p, np.zeros(len(tok_q), dtype=np.float64)
        act = np.flatnonzero(ep_sup > 0.0)
        if len(act) > 0:
            # Exact episodic copy distribution p_ep(y) = (n_y + kappa * pi_y) / (c + kappa).
            kap = batch['ep_kappa'][act].astype(np.float64)
            p[act] = (batch['ep_hit'][act].astype(np.float64) + kap * self.pi[tok_q[act]]) / (
                batch['ep_count'][act].astype(np.float64) + kap)
        return p, ep_sup.astype(np.float64)

    def _slot_probs_and_gates(self, batch):
        tok_q = batch['tok']
        n = len(tok_q)
        probs = []
        gates = np.zeros((len(self.slot_names), n), dtype=np.float64)

        for idx_o, order in enumerate((1, 2, 3)):
            p_o, c_o = self._eval_counted_batch(order, batch['local_keys'][idx_o], tok_q)
            probs.append(p_o)
            if self.local_views[order]['active']:
                gates[idx_o] = c_o / (c_o + self.local_views[order]['tau'])

        cont_taus = {'ema_8': 4.0, 'ema_64': 4.0, 'ema_256': 4.0, 'global': 4.0}
        for offset, name in enumerate(('ema_8', 'ema_64', 'ema_256', 'global'), start=3):
            x_arr = batch['global_x'] if name == 'global' else batch['ema'][int(name.split('_')[1])]
            p_c, c_c = self._eval_cont_batch(name, x_arr, tok_q)
            probs.append(p_c)
            if self.cont_views[name]['active']:
                has_hist = (x_arr[:, -1] > 0.0) if name == 'global' else (np.abs(x_arr[:, :self.encoder.context_dim]).sum(1) > 1e-7)
                gates[offset] = np.where(has_hist, c_c / (c_c + cont_taus[name]), 0.0)

        p_ep, s_ep = self._eval_episodic_batch(batch)
        probs.append(p_ep)
        if self.episodic_active:
            gates[7] = s_ep / (s_ep + 1.5)

        probs.append(self.pi[tok_q].copy())
        gates[8] = 1.0  # Smooth unigram anchor guarantees strictly positive denominator everywhere
        return np.vstack(probs), gates

    def batch_nll(self, batch, kinds=None, state=None):
        if batch is None or len(batch.get('tok', ())) == 0:
            return float(math.log(max(self.vocabulary, 2)))
        if self.encoder is None:
            return float(math.log(max(self.vocabulary, 2)))
        p_mat, g_mat = self._slot_probs_and_gates(batch)
        w = self.alpha[:, None] * g_mat
        w /= np.maximum(w.sum(0, keepdims=True), 1e-30)
        lp = np.log(np.maximum((w * p_mat).sum(0), 1e-300))
        if kinds is not None and state is not None:
            from .media import error_by_kind
            state['nll_by_kind'] = error_by_kind(lp, batch['tok'], kinds)
        return float(-lp.mean())

    def _calibrate_meta_model(self, cal_batch):
        if cal_batch is None or len(cal_batch['tok']) < 8:
            active_mask = np.array([
                self.local_views[1]['active'], self.local_views[2]['active'], self.local_views[3]['active'],
                self.cont_views['ema_8']['active'], self.cont_views['ema_64']['active'],
                self.cont_views['ema_256']['active'], self.cont_views['global']['active'],
                self.episodic_active, True,
            ], dtype=np.float64)
            self.alpha = active_mask / max(active_mask.sum(), 1.0)
            self.mean_shares = self.alpha.copy()
            return None

        p_mat, g_mat = self._slot_probs_and_gates(cal_batch)
        m_slots = len(self.slot_names)
        alpha = np.where(g_mat.sum(1) > 0, 1.0 / m_slots, 0.0)
        alpha[-1] = max(alpha[-1], 0.02)
        alpha /= alpha.sum()

        for _ in range(45):
            w_un = alpha[:, None] * g_mat
            z_g = np.maximum(w_un.sum(0, keepdims=True), 1e-30)
            w = w_un / z_g
            pred = np.maximum((w * p_mat).sum(0), 1e-300)
            resp = (w * p_mat) / pred[None, :]
            denom_m = (g_mat / z_g).sum(1)
            active = denom_m > 1e-9
            new_a = np.zeros_like(alpha)
            new_a[active] = resp[active].sum(1) / denom_m[active]
            new_a[-1] = max(new_a[-1], 1e-4)  # Preserve tiny universal backoff floor for unseen tokens
            s_a = new_a.sum()
            if s_a > 0:
                alpha = new_a / s_a

        w_final = (alpha[:, None] * g_mat)
        w_final /= np.maximum(w_final.sum(0, keepdims=True), 1e-30)
        self.alpha = alpha
        self.mean_shares = w_final.mean(1)
        pred_final = np.maximum((w_final * p_mat).sum(0), 1e-300)
        return float(-np.log(pred_final).mean())

    def _snapshot_readout(self):
        loc_snap = {}
        for o, v in self.local_views.items():
            loc_snap[o] = dict(active=v['active'], keys=v['keys'], C=v['C'], Mu32=v['Mu32'], Zk=v['Zk'])
        cont_snap = {}
        for name, st in self.cont_views.items():
            m = st['mod']
            cont_snap[name] = dict(
                active=st['active'],
                mod=None if m is None else dict(
                    mx=m['mx'], sx=m['sx'], dx=m['dx'], p_v=m['p_v'], g=m['g'], v=m['v'],
                    C=m['C'], Ux=m['Ux'], Qx=m['Qx'], Uy=m['Uy'], Uz=m['Uz'], Qz=m['Qz'],
                    gx=m['gx'], vx=m['vx'], Mu32=m['Mu32'], Zk=m['Zk'],
                ),
            )
        return dict(
            pi=self.pi.copy(),
            pi_f32=self.pi_f32.copy(),
            alpha=self.alpha.copy(),
            mean_shares=self.mean_shares.copy(),
            episodic_active=self.episodic_active,
            local=loc_snap,
            cont=cont_snap,
        )

    def _restore_readout(self, snap):
        """Restore strictly superior validated readout while keeping accumulated underlying counts intact."""
        self.pi = snap['pi']
        self.pi_f32 = snap['pi_f32']
        self.alpha = snap['alpha']
        self.mean_shares = snap['mean_shares']
        self.episodic_active = snap['episodic_active']
        for o, ls in snap['local'].items():
            # Preserve underlying U/C/keys only if keys match; otherwise keep validated readout arrays
            self.local_views[o]['active'] = ls['active']
            if len(self.local_views[o]['keys']) != len(ls['keys']) or not np.array_equal(self.local_views[o]['keys'], ls['keys']):
                # Keep full accumulated U in a shadow or align Mu32/Zk on current keys where present
                cur_k = self.local_views[o]['keys']
                pos = np.searchsorted(ls['keys'], cur_k)
                hit = (pos < len(ls['keys'])) & (ls['keys'][np.minimum(pos, max(len(ls['keys']) - 1, 0))] == cur_k)
                if hit.any():
                    self.local_views[o]['Mu32'][hit] = ls['Mu32'][pos[hit]]
                    self.local_views[o]['Zk'][hit] = ls['Zk'][pos[hit]]
            else:
                self.local_views[o]['Mu32'] = ls['Mu32']
                self.local_views[o]['Zk'] = ls['Zk']
        for name, cs in snap['cont'].items():
            self.cont_views[name]['active'] = cs['active']
            if cs['mod'] is not None and self.cont_views[name]['mod'] is not None:
                cur_m = self.cont_views[name]['mod']
                old_m = cs['mod']
                if len(cur_m['C']) == len(old_m['C']):
                    for k_ro in ('gx', 'vx', 'Mu32', 'Zk'):
                        cur_m[k_ro] = old_m[k_ro]
                else:
                    self.cont_views[name]['mod'] = old_m

    def _resolve_cal_batch(self, calibration_sequences, train_seqs):
        if calibration_sequences is not None:
            if isinstance(calibration_sequences, dict) and 'tok' in calibration_sequences:
                return calibration_sequences
            key = (id(self.encoder), id(calibration_sequences), len(calibration_sequences))
            if self._cal_batch_key == key and self._cal_batch_cached is not None:
                return self._cal_batch_cached
            cal_seqs = [np.asarray(s, np.int64).reshape(-1) for s in calibration_sequences if len(s) >= 2]
            cb = self.prepare_eval_batch(cal_seqs[:64])
            self._cal_batch_key = key
            self._cal_batch_cached = cb
            return cb

        if self._cal_cache:
            key = (id(self.encoder), id(self._cal_cache), len(self._cal_cache))
            if self._cal_batch_key == key and self._cal_batch_cached is not None:
                return self._cal_batch_cached
            cb = self.prepare_eval_batch(self._cal_cache[:64])
            self._cal_batch_key = key
            self._cal_batch_cached = cb
            return cb

        cal_source = train_seqs[:max(1, min(8, len(train_seqs)))]
        return self.prepare_eval_batch(cal_source)

    def learn_piece(self, sequences, calibration_sequences=None, progress=None, space_sequences=None):
        clean_seqs = [np.asarray(s, np.int64).reshape(-1) for s in sequences if len(s) >= 2]
        if not clean_seqs:
            return self

        if calibration_sequences is None and not self._cal_cache and len(clean_seqs) >= 32:
            n_cal = max(2, min(len(clean_seqs) // 16, 32))
            cal_idx = set(np.linspace(0, len(clean_seqs) - 1, n_cal).round().astype(int).tolist())
            self._cal_cache = [s for i, s in enumerate(clean_seqs) if i in cal_idx]
            train_seqs = [s for i, s in enumerate(clean_seqs) if i not in cal_idx]
        else:
            train_seqs = clean_seqs

        if self.encoder is None:
            init_source = [np.asarray(s, np.int64).reshape(-1) for s in space_sequences if len(s) >= 2] if space_sequences else train_seqs
            self._initialize_space(init_source if init_source else train_seqs)

        cal_batch = self._resolve_cal_batch(calibration_sequences, train_seqs)
        has_disjoint_cal = (calibration_sequences is not None or bool(self._cal_cache)) and cal_batch is not None and len(cal_batch['tok']) >= 32
        prev_cal_nll = self.batch_nll(cal_batch) if (self.steps_seen >= 1 and has_disjoint_cal) else None
        prev_snap = self._snapshot_readout() if prev_cal_nll is not None else None

        self._update_unigram(train_seqs)

        batch = self._encode_batch(train_seqs, progress=progress)
        if batch is None:
            return self

        self.steps_seen += 1
        self.tokens_seen += int(len(batch['tok']))
        self.doc_p90 = max(self.doc_p90, batch['doc_p90'])

        prev_active = self.active_view_names()
        split_tot, merge_tot = 0, 0

        # 1. Local exact views + autonomous local-order discovery
        self._accumulate_counted_view(1, batch['local_keys'][0], batch['Y'])
        for order, min_unique in ((2, 4), (3, 8)):
            self._accumulate_counted_view(order, batch['local_keys'][order - 1], batch['Y'])
            if len(self.local_views[order]['keys']) >= min_unique:
                self.local_views[order]['active'] = True

        # 2. Emergent temporal horizons discovered from document length structure + validation-gated morphogenesis
        horizon_thresholds = (('ema_8', 6.0), ('ema_64', 24.0), ('ema_256', 160.0), ('global', 8.0))
        for s_idx, (h_name, min_len) in enumerate(horizon_thresholds):
            if self.doc_p90 >= min_len and len(batch['tok']) >= 64:
                self.cont_views[h_name]['active'] = True
                x_h = batch['global_x'] if h_name == 'global' else batch['ema'][int(h_name.split('_')[1])]
                cal_xh = None
                cal_tok = None
                if cal_batch is not None:
                    cal_xh = cal_batch['global_x'] if h_name == 'global' else cal_batch['ema'][int(h_name.split('_')[1])]
                    cal_tok = cal_batch['tok']
                ev = self._accumulate_cont_view(h_name, x_h, batch['Y'], seed_offset=s_idx, cal_x=cal_xh, cal_tok=cal_tok)
                split_tot += ev['split']
                merge_tot += ev['merged']
                if progress is not None:
                    progress(dict(phase='views', rows=len(batch['tok']), total=len(batch['tok']),
                                  concepts=self.total_concepts()))

        # 3. Causal episodic view activation
        ep_rate = float((batch['ep_support'] > 0).mean()) if len(batch['ep_support']) else 0.0
        if ep_rate >= 0.005:
            self.episodic_active = True

        # 4. Calibrate Meta-Model weights on held-out transitions + monotonic calibration safeguard
        cal_nll = self._calibrate_meta_model(cal_batch)
        if prev_cal_nll is not None and cal_nll is not None and cal_nll > prev_cal_nll + 1e-6:
            # Retain strictly better validated readout while keeping underlying sufficient statistics accumulated!
            self._restore_readout(prev_snap)
            cal_nll = self._calibrate_meta_model(cal_batch)
            if cal_nll is not None and cal_nll > prev_cal_nll + 1e-6:
                self.alpha = prev_snap['alpha']
                self.mean_shares = prev_snap['mean_shares']
                cal_nll = prev_cal_nll

        now_active = self.active_view_names()
        new_views = [v for v in now_active if v not in prev_active]
        if new_views or split_tot > 0 or merge_tot > 0:
            choice_parts = []
            if new_views:
                choice_parts.append('viste +' + ','.join(new_views))
            if split_tot:
                choice_parts.append(f'+{split_tot} split')
            if merge_tot:
                choice_parts.append(f'-{merge_tot} ridondanti')
            self.races.append(dict(
                tokens=int(self.tokens_seen),
                choice=' · '.join(choice_parts),
                dim=int(self.encoder.target_dim),
                concepts=self.concepts_per_view(),
                held_out=cal_nll,
            ))
            self.races = self.races[-24:]
        return self

    def logp_sequence(self, ids, positions=None):
        ids = np.asarray(ids, np.int64).reshape(-1)
        pos = np.arange(1, len(ids), dtype=np.int64) if positions is None else np.asarray(positions, np.int64)
        pos = pos[(pos > 0) & (pos < len(ids))]
        if not len(pos):
            return np.zeros(0, dtype=np.float64)
        if self.encoder is None:
            return np.full(len(pos), -math.log(max(self.vocabulary, 2)), dtype=np.float64)

        views = self.encoder.extract_views(ids)
        src_pos = pos - 1
        tok_q = ids[pos]
        sub_batch = dict(
            local_keys=[views['local_keys'][j][src_pos] for j in range(3)],
            ema={h: views['ema_views'][h][src_pos] for h in self.CANDIDATE_EMA},
            global_x=views['global_x'][src_pos],
            ep_mu=views['ep_mu'][src_pos],
            ep_support=views['ep_support'][src_pos],
            ep_hit=views['ep_hit'][src_pos],
            ep_count=views['ep_count'][src_pos],
            ep_kappa=views['ep_kappa'][src_pos],
            tok=tok_q,
        )
        p_mat, g_mat = self._slot_probs_and_gates(sub_batch)
        w = self.alpha[:, None] * g_mat
        w /= np.maximum(w.sum(0, keepdims=True), 1e-30)
        p_pred = np.maximum((w * p_mat).sum(0), 1e-300)
        return np.log(p_pred)

    def distribution_from_snap(self, snap, temperature=1.0):
        """Full-vocabulary probability distribution at a single streaming position in ``< 1 ms``."""
        if self.encoder is None:
            return self.pi.copy()

        e_y = self.encoder.target_embeddings
        gates = np.zeros(len(self.slot_names), dtype=np.float64)
        # Collect active (weight_multiplier, mu32, zk) components for a single batched E_y @ M^T SGEMM!
        mu_rows = []
        z_rows = []
        slot_comp = [[] for _ in range(len(self.slot_names))]

        for idx_o, order in enumerate((1, 2, 3)):
            v = self.local_views[order]
            k_val = snap['local_keys'][idx_o]
            if v['active'] and k_val >= 0 and len(v['keys']) > 0:
                pos = int(np.searchsorted(v['keys'], k_val))
                if pos < len(v['keys']) and v['keys'][pos] == k_val:
                    c_val = float(v['C'][pos])
                    gates[idx_o] = c_val / (c_val + v['tau'])
                    r_idx = len(mu_rows)
                    mu_rows.append(v['Mu32'][pos])
                    z_rows.append(float(v['Zk'][pos]))
                    slot_comp[idx_o].append((1.0, r_idx))

        cont_taus = {'ema_8': 4.0, 'ema_64': 4.0, 'ema_256': 4.0, 'global': 4.0}
        for offset, name in enumerate(('ema_8', 'ema_64', 'ema_256', 'global'), start=3):
            entry = self.cont_views[name]
            mod = entry['mod']
            if not entry['active'] or mod is None or len(mod['C']) == 0:
                continue
            x_vec = snap['global_x'] if name == 'global' else snap['ema_views'][int(name.split('_')[1])]
            has_hist = (x_vec[-1] > 0.0) if name == 'global' else (float(np.abs(x_vec[:self.encoder.context_dim]).sum()) > 1e-7)
            if not has_hist:
                continue
            xn = ((x_vec - mod['mx']) / mod['sx']) * np.float32(1.0 / math.sqrt(mod['dx']))
            iv = (1.0 / mod['vx']).astype(np.float32)
            gi = (mod['gx'] * iv).astype(np.float32)
            ck = (-0.5 * (mod['gx'] ** 2 / mod['vx'] + np.log(mod['vx'])).sum(1)
                  + np.log(np.maximum(mod['C'] / max(mod['C'].sum(), 1e-12), 1e-30))).astype(np.float32)
            lg = -0.5 * ((xn * xn) @ iv.T) + (xn @ gi.T) + ck
            k_use = min(6, len(lg))
            top_i = np.argpartition(-lg, kth=k_use - 1)[:k_use] if k_use < len(lg) else np.arange(k_use)
            lgt = lg[top_i] - lg[top_i].max()
            tt = np.exp(lgt).astype(np.float64)
            tt /= tt.sum()
            eff_c = float((tt * mod['C'][top_i]).sum())
            gates[offset] = eff_c / (eff_c + cont_taus[name])
            for weight_k, c_idx in zip(tt, top_i):
                if weight_k > 1e-4:
                    r_idx = len(mu_rows)
                    mu_rows.append(mod['Mu32'][int(c_idx)])
                    z_rows.append(float(mod['Zk'][int(c_idx)]))
                    slot_comp[offset].append((float(weight_k), r_idx))

        ep_sup = float(snap['ep_support'])
        ep_follow = snap.get('ep_follow')
        if self.episodic_active and ep_sup > 0.0 and ep_follow:
            gates[7] = ep_sup / (ep_sup + 1.5)

        gates[8] = 1.0
        w_slots = self.alpha * gates
        w_slots /= max(float(w_slots.sum()), 1e-30)

        # Exact episodic copy component: w_ep * (n_v + kappa * pi_v) / (c + kappa).
        ep_part = None
        w_ep = float(w_slots[7]) if gates[7] > 0.0 else 0.0
        if w_ep > 0.0:
            kap = float(snap.get('ep_kappa', 1.0))
            den = float(snap.get('ep_count', 0.0)) + kap
            ep_part = (w_ep * kap / den) * self.pi
            f_idx = np.fromiter(ep_follow.keys(), dtype=np.int64, count=len(ep_follow))
            f_cnt = np.fromiter(ep_follow.values(), dtype=np.float64, count=len(ep_follow))
            np.add.at(ep_part, f_idx, w_ep * f_cnt / den)

        # Combine coefficients per mu_row so we compute ONE single matrix-vector product over V!
        if not mu_rows:
            probs = self.pi.copy() * (1.0 - w_ep)
            if ep_part is not None:
                probs = probs + ep_part
            probs = np.maximum(probs, 1e-300)
            probs /= probs.sum()
        else:
            coeff = np.zeros(len(mu_rows), dtype=np.float64)
            used_slot_mass = 0.0
            for s_i, comps in enumerate(slot_comp):
                ws = float(w_slots[s_i])
                if comps and ws > 0.0:
                    used_slot_mass += ws
                    for wk, r_i in comps:
                        coeff[r_i] += ws * wk / z_rows[r_i]
            backoff_mass = max(0.0, 1.0 - used_slot_mass - w_ep)
            mat_mu = np.vstack(mu_rows).astype(np.float32)  # M_act x L
            dots = e_y @ mat_mu.T                           # V x M_act
            dots += np.float32(1.0)
            np.maximum(dots, EPS_LINK, out=dots)
            sem_part = self.pi_basis * np.maximum((dots @ coeff.astype(np.float32)).astype(np.float64), 0.0)
            if ep_part is not None:
                sem_part = sem_part + ep_part
            probs = np.maximum(sem_part + backoff_mass * self.pi, 1e-300)
            probs /= probs.sum()

        temp = float(temperature or 1.0)
        if abs(temp - 1.0) > 1e-6:
            lp = np.log(np.maximum(probs, 1e-300)) / max(temp, 1e-4)
            lp -= lp.max()
            probs = np.exp(lp)
            probs /= probs.sum()
        return probs

    def active_view_names(self):
        out = []
        labels = {
            1: 'h=1 (locale)', 2: 'h=2 (coppia)', 3: 'h=3 (tripla)',
            'ema_8': 'h=8 (frase)', 'ema_64': 'h=64 (paragrafo)',
            'ema_256': 'h=256 (sezione)', 'global': 'h=∞ (prefisso intero)',
        }
        for o in (1, 2, 3):
            if self.local_views.get(o, {}).get('active') and len(self.local_views[o]['keys']) > 0:
                out.append(labels[o])
        for name in ('ema_8', 'ema_64', 'ema_256', 'global'):
            st = self.cont_views.get(name, {})
            if st.get('active') and st.get('mod') is not None and len(st['mod']['C']) > 0:
                out.append(labels[name])
        if self.episodic_active:
            out.append('episodica (prefisso)')
        return out

    def concepts_per_view(self):
        counts = []
        for o in (1, 2, 3):
            v = self.local_views.get(o, {})
            if v.get('active') and len(v.get('keys', ())):
                counts.append(int(len(v['keys'])))
        for name in ('ema_8', 'ema_64', 'ema_256', 'global'):
            st = self.cont_views.get(name, {})
            if st.get('active') and st.get('mod') is not None and len(st['mod']['C']):
                counts.append(int(len(st['mod']['C'])))
        return counts

    def active_slot_shares(self):
        shares = []
        for o_i, o in enumerate((1, 2, 3)):
            v = self.local_views.get(o, {})
            if v.get('active') and len(v.get('keys', ())):
                shares.append(float(self.mean_shares[o_i]))
        for c_i, name in enumerate(('ema_8', 'ema_64', 'ema_256', 'global'), start=3):
            st = self.cont_views.get(name, {})
            if st.get('active') and st.get('mod') is not None and len(st['mod']['C']):
                shares.append(float(self.mean_shares[c_i]))
        if self.episodic_active:
            shares.append(float(self.mean_shares[7]))
        return shares

    def total_concepts(self):
        return int(sum(self.concepts_per_view()))

    def top_predicted_tokens(self, mu_vec, top=3):
        e_y = self.encoder.target_embeddings
        dots = (e_y @ np.asarray(mu_vec, np.float32)) + np.float32(1.0)
        scores = self.pi_basis * np.maximum(dots, EPS_LINK).astype(np.float64)
        k = min(int(top), len(scores))
        idx = np.argpartition(-scores, kth=k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        tot = max(float(scores.sum()), 1e-30)
        return [(int(t), float(scores[t] / tot)) for t in idx]

    def build_graph(self, top_per_view=8, decode=None):
        if self.encoder is None:
            return {}
        tok_str = (lambda tid: str(decode([int(tid)])).strip() or f'#{int(tid)}') if decode is not None else (lambda tid: f't{int(tid)}')
        V = self.vocabulary
        nodes = []
        edges = []
        group_idx = 0

        # 1. Local views (h=1, 2, 3)
        for order in (1, 2, 3):
            v = self.local_views.get(order, {})
            if not v.get('active') or not len(v.get('C', ())):
                continue
            group_idx += 1
            masses = v['C']
            tot_m = max(float(masses.sum()), 1e-12)
            chosen = np.argsort(-masses)[:min(int(top_per_view), len(masses))]
            for place, c_i in enumerate(chosen):
                key_val = int(v['keys'][c_i])
                if order == 1:
                    ctx_toks = [key_val]
                elif order == 2 and V <= 1_000_000_000:
                    ctx_toks = [key_val // V, key_val % V]
                elif order == 3 and V <= 2_000_000:
                    ctx_toks = [key_val // (V * V), (key_val // V) % V, key_val % V]
                else:
                    ctx_toks = [key_val % V]
                enters = [tok_str(t) for t in ctx_toks]
                preds = self.top_predicted_tokens(v['Mu32'][c_i], top=3)
                follows = [tok_str(t) for t, _ in preds]
                nid = f'v{group_idx}_c{int(c_i)}'
                nodes.append(dict(
                    id=nid, group=group_idx, layer=order, concept=int(c_i),
                    mass=float(masses[c_i] / tot_m),
                    role=f'h={order}', enters=enters, follows=follows,
                    examples=enters + ['→'] + follows, heads=1,
                ))

        # 2. Continuous multi-scale views (ema_8, ema_64, ema_256, global)
        ex_norm = self.encoder.context_embeddings / np.maximum(
            np.linalg.norm(self.encoder.context_embeddings, axis=1, keepdims=True), 1e-8)
        freq_mask = self.token_counts > max(1.0, float(np.percentile(self.token_counts, 50)))
        cand_toks = np.flatnonzero(freq_mask) if freq_mask.any() else np.arange(min(V, 512))

        for layer_i, name in enumerate(('ema_8', 'ema_64', 'ema_256', 'global'), start=4):
            st = self.cont_views.get(name, {})
            mod = st.get('mod')
            if not st.get('active') or mod is None or not len(mod['C']):
                continue
            group_idx += 1
            masses = mod['C']
            tot_m = max(float(masses.sum()), 1e-12)
            chosen = np.argsort(-masses)[:min(int(top_per_view), len(masses))]
            d_ctx = self.encoder.context_dim
            for c_i in chosen:
                # Reconstruct unnormalized context prototype in E_x space to name recognized context words
                proto_x = mod['gx'][c_i, :d_ctx] * math.sqrt(mod['dx']) * mod['sx'][:d_ctx] + mod['mx'][:d_ctx]
                pn = proto_x / max(float(np.linalg.norm(proto_x)), 1e-8)
                sims = ex_norm[cand_toks] @ pn.astype(np.float32)
                top_ctx = cand_toks[np.argsort(-sims)[:2]]
                enters = [tok_str(t) for t in top_ctx]
                preds = self.top_predicted_tokens(mod['Mu32'][c_i], top=3)
                follows = [tok_str(t) for t, _ in preds]
                nid = f'v{group_idx}_c{int(c_i)}'
                nodes.append(dict(
                    id=nid, group=group_idx, layer=layer_i, concept=int(c_i),
                    mass=float(masses[c_i] / tot_m),
                    role=name, enters=enters, follows=follows,
                    examples=enters + ['→'] + follows, heads=1,
                ))

        # Link concepts with similar predicted target vectors across adjacent layers/views
        by_group = {}
        for n in nodes:
            by_group.setdefault(n['group'], []).append(n)
        g_keys = sorted(by_group)
        for idx_g in range(len(g_keys) - 1):
            g_a, g_b = by_group[g_keys[idx_g]], by_group[g_keys[idx_g + 1]]
            for na in g_a:
                set_f = set(na.get('follows') or ())
                for nb in g_b:
                    overlap = len(set_f & set(nb.get('follows') or ()))
                    if overlap > 0:
                        edges.append(dict(source=na['id'], target=nb['id'], weight=float(0.35 * overlap), kind='converge'))

        return dict(nodes=nodes, edges=edges, shown=len(nodes), total=self.total_concepts())

    def explain_answer(self, prompt_ids, produced_ids, decode):
        """Build token-by-token multi-view causal walk compatible with Step 3's ``answer_walk_view``."""
        full = np.asarray(list(prompt_ids) + list(produced_ids), np.int64)
        prompt_len = len(prompt_ids)
        words = [str(decode([int(t)])) for t in full]
        views = self.encoder.extract_views(full, include_sources=True)
        logps = self.logp_sequence(full, positions=np.arange(prompt_len, len(full), dtype=np.int64))

        steps_out = []
        for idx_step, pos in enumerate(range(prompt_len, len(full))):
            src_i = pos - 1
            snap = dict(
                local_keys=[int(views['local_keys'][j][src_i]) for j in range(3)],
                ema_views={h: views['ema_views'][h][src_i] for h in self.CANDIDATE_EMA},
                global_x=views['global_x'][src_i],
                ep_mu=views['ep_mu'][src_i],
                ep_support=float(views['ep_support'][src_i]),
                ep_count=float(views['ep_count'][src_i]),
                ep_kappa=float(views['ep_kappa'][src_i]),
                ep_follow=views['ep_follow'][src_i],
            )
            dist = self.distribution_from_snap(snap, temperature=1.0)
            top3 = np.argsort(-dist)[:3]
            says = [(str(decode([int(t)])), float(dist[t])) for t in top3]

            lit = []
            for o_i, order in enumerate((1, 2, 3)):
                v = self.local_views[order]
                k_val = snap['local_keys'][o_i]
                if v['active'] and k_val >= 0 and len(v['keys']):
                    p_k = int(np.searchsorted(v['keys'], k_val))
                    if p_k < len(v['keys']) and v['keys'][p_k] == k_val:
                        w_m = float(self.alpha[o_i] * (v['C'][p_k] / (v['C'][p_k] + v['tau'])))
                        looked = [(j, 1.0 / order) for j in range(max(0, pos - order), pos)]
                        lit.append(dict(id=f'v{o_i + 1}_c{p_k}', membership=min(1.0, w_m * 2.0), looked=looked, held=looked))

            for c_i, (name, span) in enumerate((('ema_8', 8), ('ema_64', 32), ('ema_256', 64), ('global', 64)), start=3):
                st = self.cont_views[name]
                mod = st['mod']
                if st['active'] and mod is not None and len(mod['C']) and src_i >= 1:
                    x_vec = snap['global_x'] if name == 'global' else snap['ema_views'][int(name.split('_')[1])]
                    xn = ((x_vec - mod['mx']) / mod['sx']) * np.float32(1.0 / math.sqrt(mod['dx']))
                    iv = (1.0 / mod['vx']).astype(np.float32)
                    gi = (mod['gx'] * iv).astype(np.float32)
                    lg = -0.5 * ((xn * xn) @ iv.T) + (xn @ gi.T)
                    best_k = int(np.argmax(lg))
                    start_look = 0 if name == 'global' else max(0, src_i - span)
                    idxs = np.unique(np.linspace(start_look, src_i - 1, min(4, src_i - start_look)).round().astype(int)) if src_i > start_look else []
                    looked = [(int(j), float(self.encoder.salience[full[j]])) for j in idxs]
                    lit.append(dict(id=f'v{c_i + 1}_c{best_k}', membership=float(self.mean_shares[c_i]), looked=looked, held=looked))

            ep_srcs = views['ep_sources'][src_i] or []
            ep_weight = float(self.alpha[7] * (snap['ep_support'] / (snap['ep_support'] + 1.5))) if (self.episodic_active and snap['ep_support'] > 0) else 0.0
            mem_sources = [(int(j), 1.0 / max(len(ep_srcs), 1)) for j in ep_srcs[:6]]
            lp = float(logps[idx_step])
            base_lp = float(math.log(max(float(self.pi[full[pos]]), 1e-300)))
            steps_out.append(dict(
                position=int(pos),
                token=int(full[pos]),
                logp=lp,
                levels=[dict(level=1, says=says, effect=float(lp - base_lp), lit=lit[:6])],
                memory=dict(weight=min(1.0, ep_weight), sources=mem_sources),
            ))
        return dict(prompt_length=prompt_len, words=words, steps=steps_out)

    def to_tensors(self, meta_extra=None):
        meta = dict(
            format='tabular-multiview-v1',
            vocabulary=self.vocabulary,
            eos=self.eos,
            seed=self.seed,
            max_concepts=self.max_concepts,
            requested_dim=self.requested_dim,
            auto_dim=self.auto_dim,
            episodic_active=self.episodic_active,
            tokens_seen=self.tokens_seen,
            steps_seen=self.steps_seen,
            doc_p90=self.doc_p90,
            races=self.races,
            ema_horizons=list(self.encoder.ema_horizons) if self.encoder is not None else list(self.CANDIDATE_EMA),
            max_local_order=int(self.encoder.max_local_order) if self.encoder is not None else 3,
            anchor_dim=int(self.encoder.anchor_dim) if self.encoder is not None else 24,
            local_active={str(o): bool(self.local_views.get(o, {}).get('active', False)) for o in (1, 2, 3)},
            cont_active={k: bool(self.cont_views.get(k, {}).get('active', False)) for k in ('ema_8', 'ema_64', 'ema_256', 'global')},
        )
        if meta_extra:
            meta.update(meta_extra)
        meta_bytes = np.frombuffer(json.dumps(meta, ensure_ascii=False).encode('utf-8'), dtype=np.uint8).copy()
        tensors = {
            'tabular_multiview.meta': meta_bytes,
            'token_counts': self.token_counts,
            'pi': self.pi,
            'pi_basis': self.pi_basis,
            'alpha': self.alpha,
            'mean_shares': self.mean_shares,
        }
        if self.encoder is not None:
            tensors['target_embeddings'] = self.encoder.target_embeddings
            tensors['context_embeddings'] = self.encoder.context_embeddings
            tensors['salience'] = self.encoder.salience
            for o in (1, 2, 3):
                v = self.local_views[o]
                p = f'local_{o}.'
                tensors[p + 'keys'] = v['keys']
                tensors[p + 'C'] = v['C']
                tensors[p + 'U'] = v['U']
                tensors[p + 'Mu32'] = v['Mu32']
                tensors[p + 'Zk'] = v['Zk']
            for name in ('ema_8', 'ema_64', 'ema_256', 'global'):
                mod = self.cont_views[name].get('mod')
                if mod is not None:
                    p = f'cont_{name}.'
                    for k_arr in ('mx', 'sx', 'p_v', 'g', 'v', 'C', 'Ux', 'Qx', 'Uy', 'Uz', 'Qz', 'gx', 'vx', 'Mu32', 'Zk'):
                        tensors[p + k_arr] = np.asarray(mod[k_arr])
        return tensors

    @classmethod
    def from_tensors(cls, tensors):
        meta = json.loads(bytes(np.asarray(tensors['tabular_multiview.meta'], dtype=np.uint8)).decode('utf-8'))
        eng = cls(
            vocabulary=meta['vocabulary'],
            embed_dim=meta['requested_dim'],
            max_concepts=meta['max_concepts'],
            eos=meta['eos'],
            seed=meta['seed'],
            auto_dim=meta.get('auto_dim', True),
        )
        eng.episodic_active = bool(meta.get('episodic_active', False))
        eng.tokens_seen = int(meta.get('tokens_seen', 0))
        eng.steps_seen = int(meta.get('steps_seen', 0))
        eng.doc_p90 = float(meta.get('doc_p90', 0.0))
        eng.races = list(meta.get('races') or [])
        eng.token_counts = np.asarray(tensors['token_counts'], np.float64).copy()
        eng.pi = np.asarray(tensors['pi'], np.float64).copy()
        eng.pi_f32 = eng.pi.astype(np.float32)
        eng.pi_basis = np.asarray(tensors.get('pi_basis', eng.pi), np.float64).copy()
        eng.pi_basis_f32 = eng.pi_basis.astype(np.float32)
        eng.alpha = np.asarray(tensors['alpha'], np.float64).copy()
        eng.mean_shares = np.asarray(tensors['mean_shares'], np.float64).copy()

        if 'target_embeddings' in tensors:
            eng.encoder = MultiViewTabularEncoder(
                eng.vocabulary,
                target_embeddings=np.asarray(tensors['target_embeddings'], np.float32).copy(),
                context_embeddings=np.asarray(tensors['context_embeddings'], np.float32).copy(),
                salience=np.asarray(tensors['salience'], np.float32).copy(),
                ema_horizons=tuple(meta.get('ema_horizons', cls.CANDIDATE_EMA)),
                max_local_order=int(meta.get('max_local_order', 3)),
                anchor_dim=int(meta.get('anchor_dim', 24)),
                eos=eng.eos,
                episodic=True,
            )
            eng.max_e_norm = float(np.linalg.norm(eng.encoder.target_embeddings, axis=1).max())
            base_cap = max(64, eng.max_concepts)
            caps = {1: max(eng.vocabulary, base_cap * 4, 16384),
                    2: max(base_cap * 8, 32768), 3: max(base_cap * 4, 16384)}
            kappas = {1: 3.5, 2: 3.0, 3: 3.0}
            taus = {1: 2.0, 2: 5.0, 3: 6.0}
            mins = {1: 1, 2: 2, 3: 3}
            loc_act = meta.get('local_active') or {}
            for o in (1, 2, 3):
                p = f'local_{o}.'
                eng.local_views[o] = dict(
                    keys=np.asarray(tensors[p + 'keys'], np.int64).copy(),
                    C=np.asarray(tensors[p + 'C'], np.float64).copy(),
                    U=np.asarray(tensors[p + 'U'], np.float64).copy(),
                    Mu32=np.asarray(tensors[p + 'Mu32'], np.float32).copy(),
                    Zk=np.asarray(tensors[p + 'Zk'], np.float64).copy(),
                    active=bool(loc_act.get(str(o), o == 1)),
                    kappa=kappas[o], tau=taus[o], min_count=mins[o], cap=caps[o],
                )
            cont_act = meta.get('cont_active') or {}
            for name in ('ema_8', 'ema_64', 'ema_256', 'global'):
                p = f'cont_{name}.'
                if (p + 'C') in tensors:
                    mod = {k_arr: np.asarray(tensors[p + k_arr]).copy()
                           for k_arr in ('mx', 'sx', 'p_v', 'g', 'v', 'C', 'Ux', 'Qx', 'Uy', 'Uz', 'Qz', 'gx', 'vx', 'Mu32', 'Zk')}
                    mod['dx'] = int(mod['Ux'].shape[1])
                    eng.cont_views[name] = dict(active=bool(cont_act.get(name, False)), mod=mod)
                else:
                    eng.cont_views[name] = dict(active=False, mod=None)
        return eng, meta


class TabularNextTokenModel:
    """Unified tabular next-token language model (multi-view semantic Meta-Model + explicit window baseline)."""

    def __init__(self, vocabulary, groups=None, token_vocab=None, ngram_vocab=None,
                 segments=32, window=1_048_576, eos=0, factorized=False,
                 max_concepts=4096, seed=0, semantic=False, embeddings=None,
                 decode_temperature=1.0, embed_dim=64, multiview=None, auto_dim=True,
                 **concept_options):
        self.vocabulary = int(vocabulary)
        self.eos = int(eos)
        self.factorized = bool(factorized)
        self.semantic = bool(semantic)
        self.embeddings = None if embeddings is None else np.asarray(embeddings, np.float64)
        self.decode_temperature = max(float(decode_temperature), 1e-6)
        self.max_concepts = int(max_concepts)
        self.seed = int(seed)
        self.embed_dim = int(embed_dim)
        self.concept_options = dict(concept_options)

        # Activate the unified Multi-View Tabular Meta-Model by default for semantic/general text modeling,
        # while keeping explicit discrete WindowFeatureEncoder baselines intact when semantic=False & custom vocabs are passed.
        if multiview is None:
            use_multiview = (not self.factorized) and (
                token_vocab is None and ngram_vocab is None and groups is None
            )
        else:
            use_multiview = bool(multiview)
        self.multiview = use_multiview

        if self.multiview:
            eff_dim = int(self.embeddings.shape[1]) if self.embeddings is not None else self.embed_dim
            self._engine = _MultiViewTabularEngine(
                self.vocabulary, embed_dim=eff_dim, max_concepts=self.max_concepts,
                eos=self.eos, seed=self.seed, embeddings=self.embeddings, auto_dim=auto_dim,
            )
            self.encoder = WindowFeatureEncoder(
                vocabulary, groups=groups, token_vocab=token_vocab, ngram_vocab=ngram_vocab,
                segments=segments, window=window, eos=eos,
            )
            self.model = _ReportHolder()
        else:
            if self.semantic and self.embeddings is None:
                raise ValueError('Per il target semantico esplicito senza multi-vista servono gli embedding dei token.')
            self._engine = None
            self.encoder = WindowFeatureEncoder(
                vocabulary, groups=groups, token_vocab=token_vocab, ngram_vocab=ngram_vocab,
                segments=segments, window=window, eos=eos,
            )
            self.model = None
        self.group_model = None
        self.token_models = {}
        self.embed_labels = []

    @property
    def multi_view_encoder(self):
        return None if self._engine is None else self._engine.encoder

    def _options(self):
        base = dict(max_concepts=self.max_concepts, seed=self.seed, covariance=True)
        base.update(self.concept_options)
        return base

    def _rows(self, sequences, max_rows=None, progress=None):
        enc = self._engine.encoder if (self._engine is not None and self._engine.encoder is not None) else self.encoder
        counts = [max(len(seq) - 1, 0) for seq in sequences]
        total = sum(counts)
        if max_rows and total > int(max_rows):
            chosen = []
            for count in counts:
                if not count:
                    chosen.append(np.empty(0, np.int64))
                    continue
                take = max(1, int(round(int(max_rows) * count / total)))
                take = min(take, count)
                chosen.append(np.unique(np.linspace(0, count - 1, take).round().astype(np.int64)))
        else:
            chosen = [np.arange(count, dtype=np.int64) for count in counts]
        wanted = sum(len(positions) for positions in chosen)
        done = 0
        rows, labels = [], []
        for seq, positions in zip(sequences, chosen):
            seq = np.asarray(seq, np.int64)
            if not len(positions):
                continue
            rows.append(enc.features_document(seq, positions=positions))
            labels.append(seq[positions + 1])
            done += len(positions)
            if progress is not None:
                progress(dict(phase='rows', rows=done, total=wanted))
        if not rows:
            return np.zeros((0, enc.width), np.float32), np.zeros(0, np.int64)
        return np.vstack(rows), np.concatenate(labels)

    def _fit_incremental(self, model, frame, labels, progress, bootstrap=20_000, chunk=20_000):
        model.report = progress
        first = min(len(frame), bootstrap)
        model.fit(frame.iloc[:first], labels)
        for start in range(first, len(frame), chunk):
            rho = min(0.5, max(0.05, len(frame.iloc[start:start + chunk]) / max(start + chunk, 1)))
            model.partial_fit(frame.iloc[start:start + chunk], labels, rho)
            if progress is not None:
                progress(dict(phase='update', rows=start, total=len(frame)))
        return model

    def prepare_eval_batch(self, sequences, limit=None):
        if self._engine is not None:
            return self._engine.prepare_eval_batch(sequences, limit=limit)
        return None

    def eval_batch_nll(self, batch, kinds=None, state=None):
        if self._engine is not None and batch is not None:
            return self._engine.batch_nll(batch, kinds=kinds, state=state)
        return float(math.log(max(self.vocabulary, 2)))

    def fit(self, sequences, max_rows=None, progress=None, calibration_sequences=None, space_sequences=None):
        if self._engine is not None:
            seqs = sequences
            if max_rows:
                # Truncate proportionally while keeping contiguous causal prefixes!
                total = sum(max(len(s) - 1, 0) for s in sequences)
                if total > int(max_rows):
                    trimmed = []
                    for s in sequences:
                        if len(s) < 2:
                            continue
                        take = max(2, int(round(int(max_rows) * (len(s) - 1) / total)) + 1)
                        trimmed.append(np.asarray(s, np.int64)[:min(len(s), take)])
                    seqs = trimmed
            self._engine.learn_piece(
                seqs, calibration_sequences=calibration_sequences, progress=progress, space_sequences=space_sequences,
            )
            if self._engine.encoder is not None:
                self.encoder = self._engine.encoder
            self._clear_reports()
            return self

        X, y = self._rows(sequences, max_rows=max_rows, progress=progress)
        frame = pd.DataFrame(X, columns=self.encoder.feature_names)
        self.graph_rows = frame.iloc[:2048].copy()
        if self.semantic:
            vectors = self.embeddings[y]
            self.embed_labels = [f'e{j}' for j in range(vectors.shape[1])]
            for j, label in enumerate(self.embed_labels):
                frame[label] = vectors[:, j]
            self.model = self._fit_incremental(ConceptModel(**self._options()), frame, self.embed_labels, progress)
            self._clear_reports()
            return self
        if not self.factorized or self.encoder.groups is None:
            frame['y'] = [f't{int(t)}' for t in y]
            self.model = self._fit_incremental(ConceptModel(**self._options()), frame, ['y'], progress)
            self._clear_reports()
            return self
        groups = self.encoder.groups[y]
        group_frame = frame.copy()
        group_frame['y'] = [f'g{int(g)}' for g in groups]
        self.group_model = ConceptModel(**self._options())
        self.group_model.report = progress
        self.group_model.fit(group_frame, ['y'])
        for gid in np.unique(groups):
            index = np.flatnonzero(groups == gid)
            subset = frame.iloc[index].copy()
            subset['y'] = [f't{int(t)}' for t in y[index]]
            model = ConceptModel(**self._options())
            model.report = progress
            model.fit(subset, ['y'])
            self.token_models[int(gid)] = model
        self._clear_reports()
        return self

    def partial_fit(self, sequences, max_rows=None, step=.5, progress=None, calibration_sequences=None):
        """Online additive streaming update on a new block of text without forgetting previous steps."""
        if self._engine is not None:
            return self.fit(sequences, max_rows=max_rows, progress=progress, calibration_sequences=calibration_sequences)

        X, y = self._rows(sequences, max_rows=max_rows, progress=progress)
        frame = pd.DataFrame(X, columns=self.encoder.feature_names)
        self.graph_rows = frame.iloc[:2048].copy()
        if self.semantic:
            vectors = self.embeddings[y]
            self.embed_labels = [f'e{j}' for j in range(vectors.shape[1])]
            for j, label in enumerate(self.embed_labels):
                frame[label] = vectors[:, j]
            if self.model is None:
                self.model = ConceptModel(**self._options())
                self.model.report = progress
                self.model.fit(frame, self.embed_labels)
            else:
                self.model.report = progress
                self.model.partial_fit(frame, self.embed_labels, step)
            self._clear_reports()
            return self
        if not self.factorized or self.encoder.groups is None:
            frame['y'] = [f't{int(t)}' for t in y]
            if self.model is None:
                self.model = ConceptModel(**self._options())
                self.model.report = progress
                self.model.fit(frame, ['y'])
            else:
                self.model.report = progress
                self.model.partial_fit(frame, ['y'], step)
            self._clear_reports()
            return self
        groups = self.encoder.groups[y]
        group_frame = frame.copy()
        group_frame['y'] = [f'g{int(g)}' for g in groups]
        if self.group_model is None:
            self.group_model = ConceptModel(**self._options())
            self.group_model.report = progress
            self.group_model.fit(group_frame, ['y'])
        else:
            self.group_model.report = progress
            self.group_model.partial_fit(group_frame, ['y'], step)
        for gid in np.unique(groups):
            index = np.flatnonzero(groups == gid)
            subset = frame.iloc[index].copy()
            subset['y'] = [f't{int(t)}' for t in y[index]]
            model = self.token_models.get(int(gid))
            if model is None:
                model = ConceptModel(**self._options())
                model.report = progress
                model.fit(subset, ['y'])
                self.token_models[int(gid)] = model
            else:
                model.report = progress
                model.partial_fit(subset, ['y'], step)
        self._clear_reports()
        return self

    def probabilities(self, row):
        if self._engine is not None:
            # Reconstruct snap from flat MultiViewTabularEncoder row if called directly
            enc = self._engine.encoder
            if enc is None:
                return self._engine.pi.copy(), np.arange(self.vocabulary)
            r = np.asarray(row, np.float32).reshape(-1)
            sl = enc.view_slices
            ema_v = {int(k.split('_')[1]): r[a:b] for k, (a, b) in sl.items() if k.startswith('ema_')}
            g_a, g_b = sl['global']
            ep_a, ep_b = sl.get('episodic', (0, 0))
            ep_mu = r[ep_a:ep_b - 1] if enc.episodic else np.zeros(enc.target_dim, np.float32)
            ep_sup = float(r[ep_b - 1]) if enc.episodic else 0.0
            # Match nearest token in E_x for lag 0 if invoked via raw feature vector
            ex0 = r[:enc.context_dim]
            tok0 = int(np.argmin(((enc.context_embeddings - ex0[None, :]) ** 2).sum(1)))
            snap = dict(local_keys=[tok0, -1, -1], local_x=r[sl['local'][0]:sl['local'][1]],
                        ema_views=ema_v, global_x=r[g_a:g_b], ep_mu=ep_mu, ep_support=ep_sup)
            return self._engine.distribution_from_snap(snap, temperature=self.decode_temperature), np.arange(self.vocabulary)

        frame = pd.DataFrame([row], columns=self.encoder.feature_names)
        if self.semantic:
            vector = np.asarray([float(self.model.predict(frame, label)[0]) for label in self.embed_labels])
            distance = ((self.embeddings - vector[None, :]) ** 2).sum(axis=1)
            logits = -distance / (2.0 * self.decode_temperature ** 2)
            logits -= logits.max()
            probability = np.exp(logits)
            probability /= probability.sum()
            return probability, np.arange(self.encoder.vocabulary)
        if self.model is not None:
            probability, classes = self.model.predict_proba(frame, 'y')
            full = np.full(self.encoder.vocabulary, 1e-12, np.float64)
            idx = np.asarray([int(str(c)[1:]) for c in classes], np.int64)
            full[idx] = np.asarray(probability[0], np.float64)
            full /= full.sum()
            return full, np.arange(self.encoder.vocabulary)
        if self.group_model is None:
            probability = np.full(self.encoder.vocabulary, 1.0 / max(self.encoder.vocabulary, 1), np.float64)
            return probability, np.arange(self.encoder.vocabulary)
        group_p, group_classes = self.group_model.predict_proba(frame, 'y')
        probability = np.zeros(self.encoder.vocabulary, np.float64)
        for j, gid in enumerate(group_classes):
            g = int(str(gid)[1:])
            model = self.token_models.get(g)
            if model is None:
                continue
            p, classes = model.predict_proba(frame, 'y')
            probability[np.asarray([int(str(c)[1:]) for c in classes], np.int64)] += group_p[0, j] * p[0]
        probability = np.maximum(probability, 1e-12)
        probability /= probability.sum()
        return probability, np.arange(self.encoder.vocabulary)

    def predict_proba(self, sequence):
        """Return ``(probability, token_ids)`` for the next token after ``sequence``."""
        seq = np.asarray(sequence, np.int64).reshape(-1)
        if not len(seq):
            raise ValueError('Per predire il prossimo token serve almeno un token.')
        if self._engine is not None:
            cur = self.cursor(seq)
            return cur.distribution(), np.arange(self.vocabulary, dtype=np.int64)
        return self.probabilities(self.encoder.encode(seq, len(seq) - 1))

    def next_token(self, sequence):
        probability, classes = self.predict_proba(sequence)
        return int(np.asarray(classes)[int(np.argmax(probability))])

    def distribution(self, ids):
        probability, _ = self.predict_proba(np.asarray(ids, np.int64))
        return np.asarray(probability, np.float64).reshape(-1)

    def logp(self, ids, positions=None):
        """Return log-probabilities ``log p(ids[pos] | ids[:pos]) <= 0`` for each requested position."""
        ids = np.asarray(ids, np.int64).reshape(-1)
        pos = np.arange(1, len(ids), dtype=np.int64) if positions is None else np.asarray(positions, np.int64)
        pos = pos[(pos > 0) & (pos < len(ids))]
        if not len(pos):
            return np.zeros(0, np.float64)
        if self._engine is not None:
            return self._engine.logp_sequence(ids, positions=pos)

        rows = self.encoder.features_document(ids, positions=pos - 1)
        if self.model is not None and not self.semantic:
            frame = pd.DataFrame(rows, columns=self.encoder.feature_names)
            probs, classes = self.model.predict_proba(frame, 'y')
            col_map = {int(str(c)[1:]): j for j, c in enumerate(classes)}
            out = np.empty(len(pos), np.float64)
            floor = 1e-12 / max(self.vocabulary, 1)
            for r_i, at in enumerate(pos):
                c_j = col_map.get(int(ids[at]))
                p_val = float(probs[r_i, c_j]) if c_j is not None else floor
                out[r_i] = math.log(max(p_val, 1e-300))
            return out

        values = []
        for row, at in zip(rows, pos):
            probability = np.asarray(self.probabilities(row)[0]).reshape(-1)
            values.append(math.log(max(float(probability[int(ids[at])]), 1e-300)))
        return np.asarray(values, np.float64)

    def cursor(self, ids=()):
        if self._engine is not None:
            return _MultiViewCursor(self, ids)
        return _TabularCursor(self, ids)

    prediction_cursor = cursor

    def generate(self, prompt, count=None, *, steps=None, stop=(), temperature=0.0, seed=0, cursor=None):
        """Generate tokens causally.

        * ``generate(ids, count, stop=..., temperature=..., seed=...)`` (service / OpenAI / probe contract):
          returns **only** the newly generated token IDs (up to ``count``, stopping on ``stop``).
        * ``generate(prompt, steps=N)`` or ``generate(prompt)`` (tabular unit-test contract):
          returns ``list(prompt) + new_tokens``.
        """
        return_with_prompt = count is None
        n_new = int(8 if steps is None else steps) if count is None else int(count)
        stop_set = {int(t) for t in (stop or ()) if t is not None}
        temp = float(temperature) if temperature is not None else 0.0
        rng = np.random.default_rng(int(seed))

        prompt_list = [int(t) for t in prompt]
        cur = self.cursor(prompt_list) if cursor is None else cursor
        produced = []
        for _ in range(max(0, n_new)):
            dist = cur.distribution()
            tok = _draw_token(dist, temperature=temp, rng=rng)
            if stop_set and tok in stop_set:
                break
            produced.append(tok)
            cur.observe(tok, remember=False)
        return (prompt_list + produced) if return_with_prompt else produced

    def concepts(self):
        if self._engine is not None:
            return self._engine.concepts_per_view()
        if self.model is not None and hasattr(self.model, 'statistics'):
            return [int(len(self.model.statistics.get('C', ())))]
        return []

    def context_tokens(self):
        if self._engine is not None:
            return int(self.encoder.vocabulary and 1_048_576)
        return int(getattr(self.encoder, 'window', 1_048_576))

    def describe(self, decode=None):
        """Structured telemetry for the training progress UI and checkpoints."""
        if self._engine is None:
            c_list = self.concepts()
            return dict(
                concepts_per_level=c_list,
                concepts_used=[float(c) for c in c_list],
                layer_gates=[1.0] if c_list else [],
                network_races=[],
                network=dict(
                    bytes=self.nbytes(),
                    parameters=int(sum(c_list) * max(getattr(self.encoder, 'width', 1), 1)),
                    layers=len(c_list),
                    groups=[(1, c) for c in c_list],
                    dim=int(getattr(self.encoder, 'width', 0)),
                ),
            )
        eng = self._engine
        c_list = eng.concepts_per_view()
        shares = eng.active_slot_shares()
        view_names = eng.active_view_names()
        target_dim = int(eng.encoder.target_dim) if eng.encoder is not None else self.embed_dim
        ctx_dim = int(eng.encoder.context_dim) if eng.encoder is not None else min(48, target_dim)
        table_width = int(eng.encoder.width + target_dim) if eng.encoder is not None else target_dim
        params = int(self.vocabulary * (target_dim + ctx_dim) + sum(c_list) * target_dim)
        return dict(
            concepts_per_level=c_list,
            concepts_used=[float(c) for c in c_list],
            layer_gates=shares,
            view_names=view_names,
            view_alphas=[round(float(x), 4) for x in eng.alpha],
            view_shares=[round(float(x), 4) for x in eng.mean_shares],
            network_races=list(eng.races),
            network=dict(
                bytes=self.nbytes(),
                parameters=params,
                layers=len(view_names),
                groups=[(1, c) for c in c_list],
                dim=target_dim,
                table_columns=table_width,
                view_names=view_names,
                view_shares=[round(float(x), 4) for x in shares],
                episodic_active=bool(eng.episodic_active),
                doc_p90=round(float(eng.doc_p90), 1),
            ),
        )

    def explain(self, prompt_ids, produced_ids, decode):
        if self._engine is not None and self._engine.encoder is not None:
            return self._engine.explain_answer(prompt_ids, produced_ids, decode)
        return None

    def graph(self, top=64, decode=None):
        if self._engine is not None:
            n_views = max(len(self._engine.concepts_per_view()), 1)
            per_v = max(4, min(12, int(top) // n_views))
            return self._engine.build_graph(top_per_view=per_v, decode=decode)
        if self.model is None or not hasattr(self.model, 'statistics') or not hasattr(self.model, 'assignments'):
            return {}
        s = self.model.statistics
        masses = np.asarray(s['C'], np.float64)
        if not len(masses):
            return {}
        limit = max(2, min(int(top), len(masses)))
        chosen = np.argsort(-masses)[:limit]
        rank = {int(index): place for place, index in enumerate(chosen)}
        names = list(getattr(self, 'graph_rows', None).columns) if getattr(self, 'graph_rows', None) is not None else []
        usable = [j for j, name in enumerate(names) if name not in self.embed_labels and name != 'y']
        nodes = []
        for place, index in enumerate(chosen):
            centres = np.asarray(s['U'][index], np.float64)
            features = [names[j] for j in sorted(usable, key=lambda j: -abs(centres[j]))[:5]] if names else []
            nodes.append(dict(id=f'c{int(index)}', group=1, layer=int(place // 8) + 1, concept=int(index),
                              mass=float(masses[index] / max(masses.sum(), 1e-12)),
                              role='concetto', enters=features[:2], follows=features[2:4], examples=features, heads=1))
        edges = []
        sample = getattr(self, 'graph_rows', None)
        if sample is not None and len(sample):
            try:
                t = self.model.assignments(sample)
                low, high, weight = self.model._edges(t)
                for a, b, w in zip(low, high, weight):
                    a, b = int(a), int(b)
                    if a in rank and b in rank and a != b:
                        edges.append(dict(source=f'c{a}', target=f'c{b}', weight=float(w), kind='legge insieme'))
            except Exception:
                edges = []
        return dict(nodes=nodes, edges=edges, shown=len(nodes), total=int(len(masses)))

    def nbytes(self):
        if self._engine is not None:
            tensors = self._engine.to_tensors()
            return int(sum(np.asarray(v).nbytes for v in tensors.values()))
        import pickle
        self._clear_reports()
        return len(pickle.dumps(self, protocol=pickle.HIGHEST_PROTOCOL))

    def _clear_reports(self):
        for model in (self.model, self.group_model, *self.token_models.values()):
            if model is not None and hasattr(model, 'report'):
                model.report = None

    @staticmethod
    def _save_safetensors_native(tensors, path):
        import struct
        np_to_st = {
            np.dtype('uint8'): 'U8', np.dtype('int8'): 'I8',
            np.dtype('int32'): 'I32', np.dtype('int64'): 'I64',
            np.dtype('float32'): 'F32', np.dtype('float64'): 'F64',
            np.dtype('bool'): 'BOOL',
        }
        header = {}
        chunks = []
        offset = 0
        for name in sorted(tensors.keys()):
            arr = np.ascontiguousarray(tensors[name])
            st_dt = np_to_st.get(arr.dtype.newbyteorder('='))
            if st_dt is None:
                arr = np.ascontiguousarray(arr, dtype=np.float64)
                st_dt = 'F64'
            if arr.dtype.byteorder == '>' or (arr.dtype.byteorder == '=' and struct.pack('<H', 1) != struct.pack('=H', 1)):
                arr = arr.astype(arr.dtype.newbyteorder('<'))
            raw = arr.tobytes()
            end = offset + len(raw)
            header[name] = {'dtype': st_dt, 'shape': list(arr.shape), 'data_offsets': [offset, end]}
            chunks.append(raw)
            offset = end
        hdr_bytes = json.dumps(header, separators=(',', ':')).encode('utf-8')
        pad = (-len(hdr_bytes)) % 8
        if pad:
            hdr_bytes += b' ' * pad
        if (len(hdr_bytes) & 0xFF) == 0x80:
            hdr_bytes += b'        '
        with open(path, 'wb') as stream:
            stream.write(struct.pack('<Q', len(hdr_bytes)))
            stream.write(hdr_bytes)
            for raw in chunks:
                stream.write(raw)

    @staticmethod
    def _load_safetensors_native(path):
        import struct
        st_to_np = {
            'U8': '<u1', 'I8': '<i1', 'I32': '<i4', 'I64': '<i8',
            'F32': '<f4', 'F64': '<f8', 'BOOL': '|b1',
        }
        with open(path, 'rb') as stream:
            n_hdr = struct.unpack('<Q', stream.read(8))[0]
            header = json.loads(stream.read(n_hdr).decode('utf-8'))
            body = stream.read()
        out = {}
        for name, info in header.items():
            if name == '__metadata__':
                continue
            beg, end = info['data_offsets']
            dt = np.dtype(st_to_np[info['dtype']])
            count = (end - beg) // dt.itemsize
            out[name] = np.frombuffer(body, dtype=dt, offset=beg, count=count).reshape(info['shape']).copy()
        return out

    def save(self, path):
        self._clear_reports()
        if self._engine is not None:
            tensors = self._engine.to_tensors(meta_extra=dict(decode_temperature=self.decode_temperature))
            self._save_safetensors_native(tensors, path)
            return path
        import pickle
        with open(path, 'wb') as stream:
            pickle.dump(self, stream, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as stream:
            head = stream.read(9)
        is_safetensors = (
            len(head) == 9
            and head[8:9] == b'{'
            and 2 <= int.from_bytes(head[:8], 'little') <= 64_000_000
        )
        if is_safetensors:
            try:
                from safetensors.numpy import load_file
                tensors = load_file(str(path))
            except ImportError:
                tensors = cls._load_safetensors_native(path)
            eng, meta = _MultiViewTabularEngine.from_tensors(tensors)
            obj = cls(
                eng.vocabulary,
                eos=eng.eos,
                max_concepts=eng.max_concepts,
                seed=eng.seed,
                semantic=True,
                embed_dim=eng.requested_dim,
                decode_temperature=float(meta.get('decode_temperature', 1.0)),
                multiview=True,
                auto_dim=meta.get('auto_dim', True),
            )
            obj._engine = eng
            if eng.encoder is not None:
                obj.encoder = eng.encoder
            return obj
        import pickle
        with open(path, 'rb') as stream:
            return pickle.load(stream)


def train_tabular_next_token(sequences, vocabulary, embed_dim=32, semantic=True, max_rows=None,
                             progress=None, calibration_sequences=None, space_sequences=None, **options):
    """Train the unified multi-view tabular next-token model on ``sequences``."""
    options = dict(options)
    # Strip legacy WindowFeatureEncoder-only arguments when running unified multiview mode unless semantic=False
    if semantic and options.get('multiview') is not False:
        for legacy_key in ('token_vocab', 'ngram_vocab', 'segments', 'window', 'groups'):
            options.pop(legacy_key, None)
        model = TabularNextTokenModel(
            vocabulary, semantic=True, embed_dim=embed_dim, multiview=True, **options,
        )
        model.fit(
            sequences, max_rows=max_rows, progress=progress,
            calibration_sequences=calibration_sequences, space_sequences=space_sequences,
        )
        return model

    from .unified_concept_lm import build_token_space
    train_ids = np.concatenate([np.asarray(seq, np.int64) for seq in sequences])
    embeddings = build_token_space(train_ids, vocabulary, embed_dim, eos=0)[0] if semantic else None
    model = TabularNextTokenModel(vocabulary, semantic=semantic, embeddings=embeddings, embed_dim=embed_dim, **options)
    model.fit(sequences, max_rows=max_rows, progress=progress)
    return model
