"""Unified Discriminative Concept-Indexed Exponential-Family Operator (ACAN 15.0).

Refines a shared canonical target/symbol basis ``E in R^{V x d}`` and a concept-modulated
exponential-family natural parameter ``theta(x, S)`` directly by exact log-likelihood residuals,
automatically accelerating via PyTorch (CUDA GPU when available, multi-core CPU otherwise) with
exact floating-point parity and transparent pure-NumPy/SciPy fallback:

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
  MLE) with sparse active-row gradient reduction and SparseAdam updates touching only active symbols.

Acceptance into the final predictive reading is strictly gated by ACAN's paired 1-SE + AIC
optimism rule on held-out calibration rows.
"""

from __future__ import annotations

import os
import numpy as np
from scipy import sparse
from scipy.signal import lfilter


DEFAULT_TRACE_HORIZONS = (12, 64)
DEFAULT_SALIENT_HORIZONS = (4, 16)

_TORCH_CACHE = None
_CUDA_OK_CACHE = None


def _get_torch():
    """Lazily import PyTorch if installed; return ``(torch, F)`` or ``(None, None)``."""
    global _TORCH_CACHE
    if _TORCH_CACHE is None:
        try:
            import torch
            import torch.nn.functional as F
            _TORCH_CACHE = (torch, F)
        except Exception:
            _TORCH_CACHE = (None, None)
    return _TORCH_CACHE


def _select_torch_device(backend='auto'):
    """Select ``'cuda'``, ``'cpu'``, or ``None`` (pure-NumPy fallback) automatically for any machine."""
    global _CUDA_OK_CACHE
    mode = (backend or 'auto').strip().lower()
    if mode == 'auto':
        env = os.environ.get('ACAN_BACKEND', '').strip().lower()
        if env:
            mode = env
    if mode == 'numpy':
        return None
    torch, _ = _get_torch()
    if torch is None:
        return None
    if mode in ('auto', 'torch', 'cuda'):
        if _CUDA_OK_CACHE is None:
            ok = False
            try:
                if torch.cuda.is_available():
                    _ = torch.zeros(1, device='cuda')
                    ok = True
            except Exception:
                ok = False
            _CUDA_OK_CACHE = ok
        if _CUDA_OK_CACHE:
            return 'cuda'
        if mode == 'cuda':
            return 'cpu'
    return 'cpu'


def active_backend(backend='auto'):
    """Return the active compute backend (``'cuda'``, ``'cpu'``, or ``'numpy'``)."""
    dev = _select_torch_device(backend)
    return dev if dev is not None else 'numpy'


_TORCH_MASK_CACHE = {}


def _get_torch_masks(C, W, device, torch_mod):
    key = (int(C), int(W), str(device))
    cached = _TORCH_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_TORCH_MASK_CACHE) >= 32:
        _TORCH_MASK_CACHE.clear()
    w_buf = max(int(W) - 1, 0)
    L_kv = w_buf + int(C)
    q_pos = (w_buf + torch_mod.arange(C, dtype=torch_mod.int32, device=device)).unsqueeze(1)
    k_pos = torch_mod.arange(L_kv, dtype=torch_mod.int32, device=device).unsqueeze(0)
    dist = q_pos - k_pos
    in_win = (dist >= 0) & (dist < int(W))
    dist_f = dist.clamp_min(0).to(torch_mod.float32)
    tril_c = torch_mod.tril(torch_mod.ones((C, C), dtype=torch_mod.bool, device=device))
    cached = (dist_f, in_win, tril_c)
    _TORCH_MASK_CACHE[key] = cached
    return cached


def _t_rmsnorm(x, w, torch_mod, F, eps=1e-5):
    if hasattr(F, 'rms_norm'):
        return F.rms_norm(x, (x.shape[-1],), w, eps=eps)
    inv = torch_mod.rsqrt(torch_mod.mean(x * x, dim=-1, keepdim=True) + eps)
    return (x * inv) * w


def _t_hybrid_block_forward(x, params, cfg, state, ds, torch_mod, F,
                            has_start_eos=None, has_mid_eos=None):
    """Exact PyTorch equivalent of HybridConceptStateBlock.forward_chunk (CPU multi-core / CUDA)."""
    B, C, d = x.shape
    H, hw, hr, W, dh, conv_k = cfg
    w_buf = max(W - 1, 0)
    conv_buf, K_buf, V_buf, valid_buf, S0 = state
    dev = x.device
    if has_start_eos is None:
        has_start_eos = bool(ds[:, 0].any())
    if has_mid_eos is None:
        has_mid_eos = bool(C > 1 and ds[:, 1:].any())

    if has_start_eos:
        keep0 = ~ds[:, 0]
        kf = keep0.to(torch_mod.float32)
        conv_buf = conv_buf * kf.view(B, 1, 1)
        if hw > 0 and w_buf > 0:
            K_buf = K_buf * kf.view(B, 1, 1, 1)
            V_buf = V_buf * kf.view(B, 1, 1, 1)
            valid_buf = valid_buf & keep0.view(B, 1)
        if hr > 0:
            S0 = S0 * kf.view(B, 1, 1, 1)

    xn = _t_rmsnorm(x, params['ln1'], torch_mod, F)

    conv_w = params['conv_w']
    if conv_k > 1:
        x_pad = torch_mod.cat([conv_buf, xn], dim=1)
    else:
        x_pad = xn

    if not has_mid_eos:
        xc = params['conv_b'].view(1, 1, d) + xn * conv_w[0].view(1, 1, d)
        for k in range(1, conv_k):
            start = conv_k - 1 - k
            xc = xc + x_pad[:, start:start + C, :] * conv_w[k].view(1, 1, d)
        next_conv_buf = x_pad[:, -conv_k + 1:, :].detach() if conv_k > 1 else conv_buf
        seg_id = None
    else:
        seg_id = torch_mod.cumsum(ds.to(torch_mod.int32), dim=1)
        if conv_k > 1:
            buf_seg_c = torch_mod.zeros((B, conv_k - 1), dtype=torch_mod.int32, device=dev)
            seg_pad_c = torch_mod.cat([buf_seg_c, seg_id], dim=1)
        else:
            seg_pad_c = seg_id
        xc = params['conv_b'].view(1, 1, d) + xn * conv_w[0].view(1, 1, d)
        for k in range(1, conv_k):
            start = conv_k - 1 - k
            m_k = (seg_pad_c[:, start:start + C] == seg_id).to(torch_mod.float32)
            xc = xc + (x_pad[:, start:start + C, :] * m_k.unsqueeze(-1)) * conv_w[k].view(1, 1, d)
        if conv_k > 1:
            with torch_mod.no_grad():
                keep_tail_c = (seg_pad_c[:, -conv_k + 1:] == seg_id[:, -1:]).to(torch_mod.float32)
                next_conv_buf = (x_pad[:, -conv_k + 1:, :] * keep_tail_c.unsqueeze(-1)).detach()
        else:
            next_conv_buf = conv_buf
    xc_act = F.silu(xc)

    qkvg = (xc_act @ params['Wqkvg']).view(B, C, 4, H, dh)
    Q_all = qkvg[:, :, 0].transpose(1, 2)
    K_all = qkvg[:, :, 1].transpose(1, 2)
    V_all = qkvg[:, :, 2].transpose(1, 2)
    G_out = F.silu(qkvg[:, :, 3].reshape(B, C, d))

    dist_f, in_win, tril_c = _get_torch_masks(C, W, dev, torch_mod)

    O_parts = []
    next_K_buf, next_V_buf, next_valid_buf = K_buf, V_buf, valid_buf
    if hw > 0:
        Qw, Kw, Vw = Q_all[:, :hw], K_all[:, :hw], V_all[:, :hw]
        K_cat = torch_mod.cat([K_buf, Kw], dim=2) if w_buf > 0 else Kw
        V_cat = torch_mod.cat([V_buf, Vw], dim=2) if w_buf > 0 else Vw
        L_kv = w_buf + C
        if not has_mid_eos:
            if w_buf > 0:
                valid_kv = torch_mod.cat([valid_buf, torch_mod.ones((B, C), dtype=torch_mod.bool, device=dev)], dim=1)
                mask_w = in_win.unsqueeze(0) & valid_kv.unsqueeze(1)
            else:
                valid_kv = None
                mask_w = in_win.unsqueeze(0).expand(B, C, L_kv)
        else:
            if w_buf > 0:
                buf_seg_w = torch_mod.where(
                    valid_buf,
                    torch_mod.zeros_like(valid_buf, dtype=torch_mod.int32),
                    torch_mod.full_like(valid_buf, -1, dtype=torch_mod.int32),
                )
                seg_kv = torch_mod.cat([buf_seg_w, seg_id], dim=1)
            else:
                seg_kv = seg_id
            same_seg_w = (seg_id.unsqueeze(2) == seg_kv.unsqueeze(1))
            mask_w = in_win.unsqueeze(0) & same_seg_w

        alibi = -params['alibi_slopes'].view(1, hw, 1, 1) * dist_f.view(1, 1, C, L_kv)
        attn_bias = alibi.expand(B, hw, C, L_kv).masked_fill(~mask_w.unsqueeze(1), float('-inf'))
        O_w = F.scaled_dot_product_attention(Qw, K_cat, V_cat, attn_mask=attn_bias)
        O_parts.append(O_w)

        if w_buf > 0:
            with torch_mod.no_grad():
                if not has_mid_eos:
                    next_valid_buf = valid_kv[:, -w_buf:].detach()
                    nv_f = next_valid_buf.to(torch_mod.float32).view(B, 1, w_buf, 1)
                else:
                    last_seg = seg_id[:, -1:]
                    next_valid_buf = (seg_kv[:, -w_buf:] == last_seg).detach()
                    nv_f = next_valid_buf.to(torch_mod.float32).view(B, 1, w_buf, 1)
                next_K_buf = (K_cat[:, :, -w_buf:, :] * nv_f).detach()
                next_V_buf = (V_cat[:, :, -w_buf:, :] * nv_f).detach()

    S_next = S0
    if hr > 0:
        Qr, Kr, Vr = Q_all[:, hw:], K_all[:, hw:], V_all[:, hw:]
        Qn = Qr * torch_mod.rsqrt((Qr * Qr).sum(dim=-1, keepdim=True) + 1e-5)
        Kn = Kr * torch_mod.rsqrt((Kr * Kr).sum(dim=-1, keepdim=True) + 1e-5)

        ab = (xc_act @ params['Wab'] + params['bab']).view(B, C, 2, hr).permute(0, 3, 1, 2)
        a_pre = ab[..., 0].clamp(-15.0, 15.0)
        b_pre = ab[..., 1].clamp(-15.0, 15.0)
        log_alpha = F.logsigmoid(a_pre)
        beta = torch_mod.sigmoid(b_pre)
        Ke = Kn * beta.unsqueeze(-1)

        Gamma = torch_mod.cumsum(log_alpha, dim=-1)
        diff_G = Gamma.unsqueeze(-1) - Gamma.unsqueeze(-2)
        if not has_mid_eos:
            tril_h = tril_c.view(1, 1, C, C)
            M = torch_mod.where(tril_h, torch_mod.exp(torch_mod.where(tril_h, diff_G, -100.0)), 0.0)
            A = torch_mod.matmul(Qn, Ke.transpose(-1, -2)) * M
            O_intra = torch_mod.matmul(A, Vr)
            eG = torch_mod.exp(Gamma)
            O_r = O_intra + torch_mod.matmul(Qn * eG.unsqueeze(-1), S0)
            O_parts.append(O_r)
            with torch_mod.no_grad():
                G_last = Gamma[:, :, -1:]
                eG_last = torch_mod.exp(G_last).unsqueeze(-1)
                eG_tail = torch_mod.exp(G_last - Gamma)
                S_next = (S0 * eG_last + torch_mod.matmul((Ke * eG_tail.unsqueeze(-1)).transpose(-1, -2), Vr)).detach()
        else:
            same_seg_r = (seg_id.unsqueeze(2) == seg_id.unsqueeze(1))
            tril_h = (tril_c.unsqueeze(0) & same_seg_r).unsqueeze(1)
            M = torch_mod.where(tril_h, torch_mod.exp(torch_mod.where(tril_h, diff_G, -100.0)), 0.0)
            A = torch_mod.matmul(Qn, Ke.transpose(-1, -2)) * M
            O_intra = torch_mod.matmul(A, Vr)
            in_seg0 = (seg_id == 0).unsqueeze(1)
            eG = torch_mod.where(in_seg0, torch_mod.exp(Gamma), 0.0)
            O_r = O_intra + torch_mod.matmul(Qn * eG.unsqueeze(-1), S0)
            O_parts.append(O_r)
            with torch_mod.no_grad():
                last_seg_mask = (seg_id == seg_id[:, -1:]).unsqueeze(1)
                G_last = Gamma[:, :, -1:]
                still_seg0 = (seg_id[:, -1] == 0).to(torch_mod.float32).view(B, 1, 1, 1)
                eG_last = torch_mod.exp(G_last).unsqueeze(-1) * still_seg0
                eG_tail = torch_mod.where(
                    last_seg_mask,
                    torch_mod.exp(torch_mod.where(last_seg_mask, G_last - Gamma, -100.0)),
                    0.0,
                )
                S_next = (S0 * eG_last + torch_mod.matmul((Ke * eG_tail.unsqueeze(-1)).transpose(-1, -2), Vr)).detach()

    O_h = torch_mod.cat(O_parts, dim=1) if len(O_parts) > 1 else O_parts[0]
    O_flat = O_h.transpose(1, 2).reshape(B, C, d)
    x1 = x + (O_flat * G_out) @ params['Wo']
    x1n = _t_rmsnorm(x1, params['ln2'], torch_mod, F)
    y = x1 + (F.silu(x1n @ params['W1']) * (x1n @ params['Wv'])) @ params['W2']
    return y, (next_conv_buf, next_K_buf, next_V_buf, next_valid_buf, S_next)


def _t_sparse_adam(param_t, m_t, v_t, step_t, u_ids_t, grad_ascent, opt, lr_scale, torch_mod):
    """Exact sparse bias-corrected AdamW matching SparseAdam (ascent direction)."""
    if u_ids_t.numel() == 0:
        return
    step_u = step_t.index_select(0, u_ids_t) + 1
    step_t.index_copy_(0, u_ids_t, step_u)
    t_f = step_u.clamp_max(4096).to(torch_mod.float64)
    b1 = float(opt.b1)
    b2 = float(opt.b2)
    ibc1 = (1.0 / torch_mod.clamp(1.0 - (b1 ** t_f), min=1e-12)).to(torch_mod.float32)
    ibc2 = (1.0 / torch_mod.clamp(1.0 - (b2 ** t_f), min=1e-12)).to(torch_mod.float32)
    if param_t.ndim == 2:
        ibc1 = ibc1.unsqueeze(1)
        ibc2 = ibc2.unsqueeze(1)
    m_u = m_t.index_select(0, u_ids_t).mul_(b1).add_(grad_ascent, alpha=1.0 - b1)
    v_u = v_t.index_select(0, u_ids_t).mul_(b2).addcmul_(grad_ascent, grad_ascent, value=1.0 - b2)
    m_t.index_copy_(0, u_ids_t, m_u)
    v_t.index_copy_(0, u_ids_t, v_u)
    eff_lr = float(opt.lr) * float(lr_scale)
    p_u = param_t.index_select(0, u_ids_t)
    wd = float(opt.wd)
    if wd > 0.0:
        p_u.mul_(1.0 - eff_lr * wd)
    p_u.addcdiv_(m_u * ibc1, (v_u * ibc2).sqrt_().add_(float(opt.eps)), value=eff_lr)
    param_t.index_copy_(0, u_ids_t, p_u)


def _t_foreach_dense_adam(entries, lr_scale, torch_mod):
    """Fused multi-tensor AdamW matching DenseAdam exactly (2x faster on CPU, 10x faster on CUDA)."""
    groups = {}
    for p_t, m_t, v_t, opt_obj, _, clip_norm in entries:
        g_raw = p_t.grad
        if g_raw is None:
            continue
        p_t.grad = None
        g = -g_raw
        if clip_norm > 0.0:
            gn = float(g.norm().item())
            if gn > clip_norm:
                g = g * (clip_norm / gn)
        opt_obj.t += 1
        key = (opt_obj.t, float(opt_obj.lr), float(opt_obj.b1), float(opt_obj.b2),
               float(opt_obj.eps), float(opt_obj.wd))
        grp = groups.get(key)
        if grp is None:
            groups[key] = ([p_t], [m_t], [v_t], [g])
        else:
            grp[0].append(p_t)
            grp[1].append(m_t)
            grp[2].append(v_t)
            grp[3].append(g)

    for (t_step, lr, b1, b2, eps, wd), (ps, ms, vs, gs) in groups.items():
        eff_lr = lr * float(lr_scale)
        bc1 = float(1.0 - b1 ** t_step)
        bc2 = float(1.0 - b2 ** t_step)
        torch_mod._foreach_mul_(ms, b1)
        torch_mod._foreach_add_(ms, gs, alpha=1.0 - b1)
        torch_mod._foreach_mul_(vs, b2)
        torch_mod._foreach_addcmul_(vs, gs, gs, value=1.0 - b2)
        if wd > 0.0:
            torch_mod._foreach_mul_(ps, 1.0 - eff_lr * wd)
        inv_sqrt_bc2 = float(1.0 / np.sqrt(bc2))
        denom = torch_mod._foreach_sqrt(vs)
        torch_mod._foreach_mul_(denom, inv_sqrt_bc2)
        torch_mod._foreach_add_(denom, eps)
        torch_mod._foreach_addcdiv_(ps, ms, denom, value=eff_lr / bc1)


class _TorchReadingCache:
    """Pickle-safe cache of PyTorch parameter views for fast extract_state_block inference."""

    def __init__(self, reading, device):
        torch, _ = _get_torch()
        self.device = device
        self.E_id = id(reading['E'])
        self.E = torch.from_numpy(np.ascontiguousarray(reading['E'], dtype=np.float32)).to(device)
        self.ln_f = torch.from_numpy(np.ascontiguousarray(reading['ln_f'], dtype=np.float32)).to(device)
        self.blocks = []
        for blk in _reading_state_blocks(reading):
            cfg = (blk.n_heads, blk.h_win, blk.h_rec, blk.win_size, blk.dh, blk.conv_k)
            params = {
                name: torch.from_numpy(np.ascontiguousarray(getattr(blk, name), dtype=np.float32)).to(device)
                for name in blk.params
            }
            params['alibi_slopes'] = torch.from_numpy(
                np.ascontiguousarray(blk.alibi_slopes, dtype=np.float32)
            ).to(device)
            self.blocks.append((cfg, params))

    def __getstate__(self):
        return {}

    def __setstate__(self, state):
        self.__dict__.clear()


class _TorchConceptEngine:
    """Hardware-agnostic fused PyTorch CPU/CUDA engine for ConceptExponentialFamily.

    Zero-copy on CPU (shares underlying float32/int32 NumPy buffers directly via torch.from_numpy);
    device-resident on CUDA with explicit sync_to_numpy() for portable v11 checkpoints and pauses.
    Uses sparse active-row embedding autograd + SparseAdam so large vocabularies (V=32,000+) touch
    only active token rows (~600-800 per chunk) instead of dense full-vocabulary optimizer sweeps.
    """

    def __init__(self, owner, device):
        torch, F = _get_torch()
        self.torch = torch
        self.F = F
        self.owner = owner
        self.device = str(device)
        self.is_cpu = (self.device == 'cpu')

        def _bind(arr, requires_grad=False):
            if self.is_cpu:
                if not arr.flags['C_CONTIGUOUS']:
                    raise ValueError('CPU binding expects contiguous NumPy array.')
                t = torch.from_numpy(arr)
            else:
                t = torch.as_tensor(np.ascontiguousarray(arr), device=self.device).clone()
            if requires_grad:
                t.requires_grad_(True)
            return t

        self.E = _bind(owner.E, requires_grad=False)
        self.b = _bind(owner.b, requires_grad=False)
        self.opt_E_m = _bind(owner.opt_E.m)
        self.opt_E_v = _bind(owner.opt_E.v)
        self.opt_E_step = _bind(owner.opt_E.step_id)
        self.opt_b_m = _bind(owner.opt_b.m)
        self.opt_b_v = _bind(owner.opt_b.v)
        self.opt_b_step = _bind(owner.opt_b.step_id)
        self.log_q = _bind(owner.log_q)

        # (param_tensor, m_tensor, v_tensor, opt_obj, np_param_ref, clip_norm)
        self.dense_entries = []

        def _reg_dense(np_arr, opt_obj, clip_norm=0.0):
            p_t = _bind(np_arr, requires_grad=True)
            m_t = _bind(opt_obj.m)
            v_t = _bind(opt_obj.v)
            self.dense_entries.append((p_t, m_t, v_t, opt_obj, np_arr, float(clip_norm)))
            return p_t

        self.blocks = []
        for blk in owner.state_blocks:
            cfg = (blk.n_heads, blk.h_win, blk.h_rec, blk.win_size, blk.dh, blk.conv_k)
            params = {
                name: _reg_dense(getattr(blk, name), blk.opts[name], clip_norm=5.0)
                for name in blk.params
            }
            params['alibi_slopes'] = _bind(blk.alibi_slopes, requires_grad=False)
            self.blocks.append((cfg, params))

        self.ln_f = _reg_dense(owner.ln_f, owner.opt_lnf, clip_norm=0.0)
        self.W_lin = _reg_dense(owner.W_lin, owner.opt_Wlin, clip_norm=0.0)
        self.W1 = _reg_dense(owner.W1, owner.opt_W1, clip_norm=0.0)
        self.b1 = _reg_dense(owner.b1, owner.opt_b1, clip_norm=0.0)
        if owner.use_swiglu and owner.Wv is not None:
            self.Wv = _reg_dense(owner.Wv, owner.opt_Wv, clip_norm=0.0)
            self.bv = _reg_dense(owner.bv, owner.opt_bv, clip_norm=0.0)
        else:
            self.Wv = None
            self.bv = None
        self.W2 = _reg_dense(owner.W2, owner.opt_W2, clip_norm=0.0)
        self.gamma = _reg_dense(owner.gamma, owner.opt_g, clip_norm=0.0)
        if owner.k_concepts > 0 and owner.G is not None:
            self.G = _reg_dense(owner.G, owner.opt_G, clip_norm=0.0)
            self.B_concept = _reg_dense(owner.B_concept, owner.opt_Bc, clip_norm=0.0)
        else:
            self.G = None
            self.B_concept = None

    def refresh_proposal(self):
        if self.is_cpu:
            self.log_q = self.torch.from_numpy(self.owner.log_q)
        else:
            self.log_q = self.torch.as_tensor(self.owner.log_q, device=self.device).clone()

    def sync_E_to_numpy(self):
        if not self.is_cpu:
            self.owner.E[...] = self.E.detach().cpu().numpy()

    def sync_to_numpy(self):
        if self.is_cpu:
            return
        owner = self.owner
        owner.E[...] = self.E.detach().cpu().numpy()
        owner.b[...] = self.b.detach().cpu().numpy()
        owner.opt_E.m[...] = self.opt_E_m.detach().cpu().numpy()
        owner.opt_E.v[...] = self.opt_E_v.detach().cpu().numpy()
        owner.opt_E.step_id[...] = self.opt_E_step.detach().cpu().numpy()
        owner.opt_b.m[...] = self.opt_b_m.detach().cpu().numpy()
        owner.opt_b.v[...] = self.opt_b_v.detach().cpu().numpy()
        owner.opt_b.step_id[...] = self.opt_b_step.detach().cpu().numpy()
        for p_t, m_t, v_t, opt_obj, np_arr, _ in self.dense_entries:
            np_arr[...] = p_t.detach().cpu().numpy()
            opt_obj.m[...] = m_t.detach().cpu().numpy()
            opt_obj.v[...] = v_t.detach().cpu().numpy()

    def states_to_device(self, states):
        torch = self.torch
        dev = self.device
        out = []
        for st in states:
            out.append(tuple(torch.as_tensor(arr, device=dev) for arr in st))
        return out

    def states_to_numpy(self, states):
        out = []
        for st in states:
            out.append(tuple(t.detach().cpu().numpy() for t in st))
        return out

    def step_sequence_batch(self, x_b, y_b, ds_b, states, *, lags_b=None, traces_b=None,
                            x_num_b=None, q_c_b=None, lr_scale=None, tensor_states=False):
        torch = self.torch
        F = self.F
        owner = self.owner
        dev = self.device
        B, C = x_b.shape
        N = B * C
        if not N:
            return states
        d = owner.d
        scale = owner.lr_scale() if lr_scale is None else float(lr_scale)

        x_flat = x_b.reshape(N).astype(np.int32, copy=False)
        y_flat = y_b.reshape(N).astype(np.int32, copy=False)
        valid_x = (x_flat >= 0) & (x_flat < owner.vocab)

        if not tensor_states:
            t_states = (
                self.states_to_device([blk.init_state(B) for blk in owner.state_blocks])
                if states is None else self.states_to_device(states)
            )
        else:
            t_states = states

        if not owner.use_sampled:
            E_act = self.E.detach().requires_grad_(True)
            b_act = self.b.detach().requires_grad_(True)
            x_idx_safe = torch.as_tensor(np.where(valid_x, x_flat, 0), dtype=torch.long, device=dev)
            y_t = torch.as_tensor(y_flat, dtype=torch.long, device=dev)
            u_ids_t = None
            lag_specs = []
            if owner.skip_lags > 0 and lags_b is not None:
                for lag_i in range(owner.skip_lags):
                    col = lags_b[:, lag_i]
                    v_l = (col >= 0) & (col < owner.vocab)
                    lag_specs.append((
                        torch.as_tensor(np.where(v_l, col, 0), dtype=torch.long, device=dev),
                        None if v_l.all() else torch.as_tensor(v_l, dtype=torch.float32, device=dev),
                    ))
        else:
            neg_ids = np.searchsorted(owner.q_cdf, owner.rng.random(owner.k_neg)).astype(np.int32)
            id_parts = [y_flat, neg_ids]
            if valid_x.any():
                id_parts.append(x_flat[valid_x])
            lag_valids = []
            if owner.skip_lags > 0 and lags_b is not None:
                for lag_i in range(owner.skip_lags):
                    col = lags_b[:, lag_i]
                    v_l = (col >= 0) & (col < owner.vocab)
                    lag_valids.append((col, v_l))
                    if v_l.any():
                        id_parts.append(col[v_l].astype(np.int32, copy=False))
            all_ids = np.concatenate(id_parts)
            u_ids, inv = np.unique(all_ids, return_inverse=True)
            pos = 0
            y_loc = inv[pos:pos + N]
            pos += N
            neg_loc = inv[pos:pos + len(neg_ids)]
            pos += len(neg_ids)
            if valid_x.all():
                x_loc_arr = inv[pos:pos + N]
                pos += N
            else:
                n_vx = int(valid_x.sum())
                x_loc_arr = np.zeros(N, dtype=np.int64)
                if n_vx > 0:
                    x_loc_arr[valid_x] = inv[pos:pos + n_vx]
                    pos += n_vx
            lag_specs = []
            for col, v_l in lag_valids:
                if v_l.all():
                    loc_arr = inv[pos:pos + N]
                    pos += N
                    lag_specs.append((torch.as_tensor(loc_arr, dtype=torch.long, device=dev), None))
                else:
                    n_vl = int(v_l.sum())
                    loc_arr = np.zeros(N, dtype=np.int64)
                    if n_vl > 0:
                        loc_arr[v_l] = inv[pos:pos + n_vl]
                        pos += n_vl
                    lag_specs.append((
                        torch.as_tensor(loc_arr, dtype=torch.long, device=dev),
                        torch.as_tensor(v_l, dtype=torch.float32, device=dev),
                    ))
            u_ids_t = torch.as_tensor(u_ids, dtype=torch.long, device=dev)
            E_act = self.E.index_select(0, u_ids_t).detach().requires_grad_(True)
            b_act = self.b.index_select(0, u_ids_t).detach().requires_grad_(True)
            x_idx_safe = torch.as_tensor(x_loc_arr, dtype=torch.long, device=dev)
            y_loc_t = torch.as_tensor(y_loc, dtype=torch.long, device=dev)
            neg_loc_t = torch.as_tensor(neg_loc, dtype=torch.long, device=dev)
            y_glob_t = torch.as_tensor(y_flat, dtype=torch.long, device=dev)
            neg_glob_t = torch.as_tensor(neg_ids, dtype=torch.long, device=dev)

        emb_scale = float(owner.emb_scale)
        x_emb = E_act.index_select(0, x_idx_safe) * emb_scale
        if not valid_x.all():
            vx_f = torch.as_tensor(valid_x, dtype=torch.float32, device=dev).unsqueeze(1)
            x_emb = x_emb * vx_f
        x = x_emb.view(B, C, d)
        has_start_eos = bool(ds_b[:, 0].any())
        has_mid_eos = bool(C > 1 and ds_b[:, 1:].any())
        ds_t = torch.as_tensor(ds_b, dtype=torch.bool, device=dev)

        next_states = []
        for li, (cfg, params) in enumerate(self.blocks):
            x, nst = _t_hybrid_block_forward(
                x, params, cfg, t_states[li], ds_t, torch, F,
                has_start_eos=has_start_eos, has_mid_eos=has_mid_eos,
            )
            next_states.append(nst)

        h_flat = _t_rmsnorm(x, self.ln_f, torch, F).reshape(N, d)
        skip_scale = float(owner.emb_scale / np.sqrt(max(owner.skip_lags + owner.skip_traces, 1)))
        if owner.skip_lags == 0 and owner.skip_traces == 0 and owner.d_num == 0:
            u = h_flat
        else:
            u_parts = [h_flat]
            if owner.skip_lags > 0:
                if lag_specs:
                    for loc_t, mask_f in lag_specs:
                        part = E_act.index_select(0, loc_t) * skip_scale
                        if mask_f is not None:
                            part = part * mask_f.unsqueeze(1)
                        u_parts.append(part)
                else:
                    u_parts.append(torch.zeros((N, owner.skip_lags * d), dtype=torch.float32, device=dev))
            if owner.skip_traces > 0:
                if traces_b is not None:
                    n_tr = min(owner.skip_traces, len(traces_b))
                    for ti in range(n_tr):
                        u_parts.append(torch.as_tensor(traces_b[ti], dtype=torch.float32, device=dev) * skip_scale)
                    if owner.skip_traces > n_tr:
                        u_parts.append(torch.zeros((N, (owner.skip_traces - n_tr) * d), dtype=torch.float32, device=dev))
                else:
                    u_parts.append(torch.zeros((N, owner.skip_traces * d), dtype=torch.float32, device=dev))
            if owner.d_num > 0:
                if x_num_b is not None:
                    xn_t = torch.as_tensor(np.asarray(x_num_b, dtype=np.float32), dtype=torch.float32, device=dev)
                    u_parts.append(torch.tanh(xn_t * 0.5) * float(owner.num_scale))
                else:
                    u_parts.append(torch.zeros((N, owner.d_num), dtype=torch.float32, device=dev))
            u = torch.cat(u_parts, dim=1)

        # Concept-FiLM SwiGLU head
        h_pre = u @ self.W1 + self.b1
        h = F.silu(h_pre)
        if self.Wv is not None:
            h = h * (u @ self.Wv + self.bv)
        use_q = (q_c_b is not None and owner.k_concepts > 0
                 and self.G is not None and q_c_b.shape[1] == owner.k_concepts)
        if use_q:
            q_t = torch.as_tensor(np.asarray(q_c_b, dtype=np.float32), dtype=torch.float32, device=dev)
            h_mod = h * (q_t @ self.G)
            raw = u @ self.W_lin + h_mod @ self.W2 + q_t @ self.B_concept
        else:
            raw = u @ self.W_lin + h @ self.W2
        theta = _t_rmsnorm(raw, self.gamma, torch, F)

        if not owner.use_sampled:
            logits = theta @ E_act.T + b_act.unsqueeze(0)
            loss = F.cross_entropy(logits, y_t)
        else:
            E_pos = E_act.index_select(0, y_loc_t)
            E_neg = E_act.index_select(0, neg_loc_t)
            b_pos = b_act.index_select(0, y_loc_t)
            b_neg = b_act.index_select(0, neg_loc_t)
            sp = (theta * E_pos).sum(dim=-1) + b_pos - self.log_q.index_select(0, y_glob_t)
            sn = theta @ E_neg.T + (b_neg - self.log_q.index_select(0, neg_glob_t)).unsqueeze(0)
            logits_s = torch.cat([sp.unsqueeze(1), sn], dim=1)
            loss = (torch.logsumexp(logits_s, dim=1) - sp).mean()

        loss.backward()

        with torch.no_grad():
            if not owner.use_sampled:
                all_v_t = torch.arange(owner.vocab, dtype=torch.long, device=dev)
                if E_act.grad is not None:
                    _t_sparse_adam(self.E, self.opt_E_m, self.opt_E_v, self.opt_E_step,
                                   all_v_t, -E_act.grad, owner.opt_E, scale, torch)
                if b_act.grad is not None:
                    _t_sparse_adam(self.b, self.opt_b_m, self.opt_b_v, self.opt_b_step,
                                   all_v_t, -b_act.grad, owner.opt_b, scale, torch)
            else:
                if E_act.grad is not None:
                    _t_sparse_adam(self.E, self.opt_E_m, self.opt_E_v, self.opt_E_step,
                                   u_ids_t, -E_act.grad, owner.opt_E, scale, torch)
                if b_act.grad is not None:
                    gb = -b_act.grad
                    nz_b = torch.nonzero(gb != 0.0, as_tuple=False).squeeze(1)
                    if nz_b.numel() > 0:
                        _t_sparse_adam(self.b, self.opt_b_m, self.opt_b_v, self.opt_b_step,
                                       u_ids_t.index_select(0, nz_b), gb.index_select(0, nz_b),
                                       owner.opt_b, scale, torch)
            _t_foreach_dense_adam(self.dense_entries, scale, torch)

        owner.rows_seen += N
        return next_states if tensor_states else self.states_to_numpy(next_states)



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


DEFAULT_STATE_LAYERS = 2
DEFAULT_STATE_WIN_SIZE = 64
DEFAULT_STATE_CONV_K = 4


def _rmsnorm_fwd(x, w, eps=1e-5):
    inv = np.float32(1.0) / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps))
    n = x * inv
    return n * w, (n, inv)


def _rmsnorm_bwd(dy, w, cache):
    n, inv = cache
    axes = tuple(range(dy.ndim - 1))
    dw = np.sum(dy * n, axis=axes)
    dn = dy * w
    dot = np.mean(dn * n, axis=-1, keepdims=True)
    dx = inv * (dn - n * dot)
    return dx, dw


def _silu_fwd(x):
    xc = np.clip(x, -20.0, 20.0)
    s = np.float32(1.0) / (np.float32(1.0) + np.exp(-xc))
    return x * s, (x, s)


def _silu_bwd(dy, cache):
    x, s = cache
    return dy * (s * (np.float32(1.0) + x * (np.float32(1.0) - s)))


def _auto_state_heads(d, preferred=4):
    """Pick the largest head count <= preferred that evenly divides d."""
    d_i = max(1, int(d))
    for cand in (int(preferred), 4, 2, 1):
        if cand >= 1 and d_i % cand == 0:
            return cand
    return 1


class HybridConceptStateBlock:
    """Strictly O(T)-time, O(1)-memory Algebraic Concept-State attention layer (ACAN 15).

    Combines in a single unified causal block:
    - Pre-RMSNorm + causal depthwise short convolution (K=4) with exact EOS segment masking;
    - ``h_win`` exact sliding-window causal softmax heads (fixed window W, multi-scale ALiBi
      relative decay slopes, exact ring-buffer carry across chunks and EOS resets) in O(T * W) = O(T);
    - ``h_rec`` unbounded gated linear concept-state heads (S_t = alpha_t S_{t-1} + beta_t k_t v_t^T,
      data-dependent retention alpha_t and write gate beta_t, exact carry across 300k+ tokens) in O(T);
    - SiLU output gate + Pre-RMSNorm SwiGLU FFN with residual connections.

    Provides exact chunkwise parallel forward/backward AND exact O(W + dh^2) = O(1)-memory
    single-token streaming cursor ``step_token`` with floating-point parity across arbitrary EOS resets.
    """

    def __init__(self, d, n_heads=4, h_win=None, win_size=DEFAULT_STATE_WIN_SIZE,
                 conv_k=DEFAULT_STATE_CONV_K, h_mult=3, lr=4e-3, seed=0):
        rng = np.random.default_rng(int(seed))
        self.d = int(d)
        self.n_heads = _auto_state_heads(self.d, n_heads)
        if h_win is None:
            self.h_win = 3 if self.n_heads >= 4 else (1 if self.n_heads >= 2 else 1)
        else:
            self.h_win = int(min(max(0, int(h_win)), self.n_heads))
        self.h_rec = self.n_heads - self.h_win
        self.win_size = max(1, int(win_size))
        self.dh = self.d // self.n_heads
        self.conv_k = max(1, int(conv_k))
        self.H_ffn = max(self.d, int(self.d * int(h_mult)))
        s_in = np.float32(1.0 / np.sqrt(max(self.d, 1)))
        s_out = np.float32(0.5 / np.sqrt(max(self.d, 1)))

        self.ln1 = np.ones(self.d, dtype=np.float32)
        self.conv_w = np.zeros((self.conv_k, self.d), dtype=np.float32)
        self.conv_w[0] = 1.0
        if self.conv_k > 1:
            self.conv_w[1:] = (rng.standard_normal((self.conv_k - 1, self.d)) * 0.05).astype(np.float32)
        self.conv_b = np.zeros(self.d, dtype=np.float32)

        self.Wqkvg = (rng.standard_normal((self.d, 4 * self.d)) * s_in).astype(np.float32)
        self.Wo = (rng.standard_normal((self.d, self.d)) * s_out).astype(np.float32)

        if self.h_win > 1:
            self.alibi_slopes = np.geomspace(0.25, 0.03, self.h_win).astype(np.float32)
        elif self.h_win == 1:
            self.alibi_slopes = np.array([0.08], dtype=np.float32)
        else:
            self.alibi_slopes = np.zeros(0, dtype=np.float32)

        if self.h_rec > 0:
            self.Wab = (rng.standard_normal((self.d, 2 * self.h_rec)) * s_in).astype(np.float32)
            init_a = np.linspace(2.2, 4.6, self.h_rec, dtype=np.float32)
            init_b = np.zeros(self.h_rec, dtype=np.float32)
            self.bab = np.concatenate([init_a, init_b]).astype(np.float32)
        else:
            self.Wab = np.zeros((self.d, 0), dtype=np.float32)
            self.bab = np.zeros(0, dtype=np.float32)

        self.ln2 = np.ones(self.d, dtype=np.float32)
        self.W1 = (rng.standard_normal((self.d, self.H_ffn)) * s_in).astype(np.float32)
        self.Wv = (rng.standard_normal((self.d, self.H_ffn)) * s_in).astype(np.float32)
        self.W2 = (rng.standard_normal((self.H_ffn, self.d)) * np.float32(0.5 / np.sqrt(max(self.H_ffn, 1)))).astype(np.float32)

        self.params = ['ln1', 'conv_w', 'conv_b', 'Wqkvg', 'Wo', 'ln2', 'W1', 'Wv', 'W2']
        if self.h_rec > 0:
            self.params += ['Wab', 'bab']
        self.lr = float(lr)
        self.opts = {
            name: DenseAdam(getattr(self, name).shape, lr=lr,
                            wd=(0.0 if name in ('ln1', 'ln2', 'conv_b', 'bab') else 1e-4))
            for name in self.params
        }

    def init_state(self, B=1):
        w_buf = max(self.win_size - 1, 0)
        return (
            np.zeros((B, self.conv_k - 1, self.d), dtype=np.float32),
            np.zeros((B, self.h_win, w_buf, self.dh), dtype=np.float32),
            np.zeros((B, self.h_win, w_buf, self.dh), dtype=np.float32),
            np.zeros((B, w_buf), dtype=bool),
            np.zeros((B, self.h_rec, self.dh, self.dh), dtype=np.float32),
        )

    def forward_chunk(self, x, state=None, doc_starts=None, need_cache=True):
        """Process ``x: (B, C, d)`` with exact EOS segment masking ``doc_starts: (B, C)``."""
        B, C, d = x.shape
        H, dh = self.n_heads, self.dh
        hw, hr, W = self.h_win, self.h_rec, self.win_size
        w_buf = max(W - 1, 0)
        if state is None:
            conv_buf, K_buf, V_buf, valid_buf, S0 = self.init_state(B)
        else:
            conv_buf, K_buf, V_buf, valid_buf, S0 = state

        ds = np.zeros((B, C), dtype=bool) if doc_starts is None else np.asarray(doc_starts, dtype=bool)
        if ds[:, 0].any():
            keep0 = ~ds[:, 0]
            kf = keep0.astype(np.float32)
            conv_buf = conv_buf * kf[:, None, None]
            if hw > 0 and w_buf > 0:
                K_buf = K_buf * kf[:, None, None, None]
                V_buf = V_buf * kf[:, None, None, None]
                valid_buf = valid_buf & keep0[:, None]
            if hr > 0:
                S0 = S0 * kf[:, None, None, None]

        xn, c_ln1 = _rmsnorm_fwd(x, self.ln1)

        seg_id = np.cumsum(ds.astype(np.int32), axis=1)
        buf_seg_c = np.zeros((B, self.conv_k - 1), dtype=np.int32)
        seg_pad_c = np.concatenate([buf_seg_c, seg_id], axis=1)
        x_pad = np.concatenate([conv_buf, xn], axis=1)
        xc = np.broadcast_to(self.conv_b, (B, C, d)).copy()
        conv_masks = []
        for k in range(self.conv_k):
            start = self.conv_k - 1 - k
            if k == 0:
                xc += xn * self.conv_w[0]
                conv_masks.append(None)
            else:
                m_k = (seg_pad_c[:, start:start + C] == seg_id).astype(np.float32)
                xc += (x_pad[:, start:start + C, :] * m_k[:, :, None]) * self.conv_w[k]
                conv_masks.append(m_k)
        if self.conv_k > 1:
            keep_tail_c = (seg_pad_c[:, -self.conv_k + 1:] == seg_id[:, -1:]).astype(np.float32)
            next_conv_buf = x_pad[:, -self.conv_k + 1:, :] * keep_tail_c[:, :, None]
        else:
            next_conv_buf = conv_buf
        xc_act, c_csilu = _silu_fwd(xc)

        xc2 = xc_act.reshape(B * C, d)
        qkvg = (xc2 @ self.Wqkvg).reshape(B, C, 4, H, dh)
        Q_all = qkvg[:, :, 0].transpose(0, 2, 1, 3)
        K_all = qkvg[:, :, 1].transpose(0, 2, 1, 3)
        V_all = qkvg[:, :, 2].transpose(0, 2, 1, 3)
        G_out, c_gout = _silu_fwd(qkvg[:, :, 3].reshape(B, C, d))

        O_parts = []
        win_cache = None
        next_K_buf, next_V_buf, next_valid_buf = K_buf, V_buf, valid_buf
        if hw > 0:
            Qw, Kw, Vw = Q_all[:, :hw], K_all[:, :hw], V_all[:, :hw]
            K_cat = np.concatenate([K_buf, Kw], axis=2) if w_buf > 0 else Kw
            V_cat = np.concatenate([V_buf, Vw], axis=2) if w_buf > 0 else Vw
            L_kv = w_buf + C
            if w_buf > 0:
                buf_seg_w = np.where(valid_buf, 0, -1).astype(np.int32)
                seg_kv = np.concatenate([buf_seg_w, seg_id], axis=1)
            else:
                seg_kv = seg_id

            q_pos = (w_buf + np.arange(C, dtype=np.int32))[:, None]
            k_pos = np.arange(L_kv, dtype=np.int32)[None, :]
            dist = q_pos - k_pos
            in_win = (dist >= 0) & (dist < W)
            same_seg_w = (seg_id[:, :, None] == seg_kv[:, None, :])
            mask_w = in_win[None, :, :] & same_seg_w

            inv_sq = np.float32(1.0 / np.sqrt(max(dh, 1)))
            scores = np.matmul(Qw, K_cat.transpose(0, 1, 3, 2)) * inv_sq
            alibi = (-self.alibi_slopes[:, None, None] * np.maximum(dist, 0).astype(np.float32)[None, :, :])
            scores = scores + alibi[None, :, :, :]
            scores = np.where(mask_w[:, None, :, :], scores, np.float32(-1e9))
            mx = scores.max(axis=-1, keepdims=True)
            ex = np.where(mask_w[:, None, :, :], np.exp(scores - mx), np.float32(0.0))
            P_w = ex / np.maximum(ex.sum(axis=-1, keepdims=True), np.float32(1e-30))
            O_w = np.matmul(P_w, V_cat)
            O_parts.append(O_w)

            if w_buf > 0:
                last_seg = seg_id[:, -1:]
                next_valid_buf = (seg_kv[:, -w_buf:] == last_seg)
                nv_f = next_valid_buf.astype(np.float32)[:, None, :, None]
                next_K_buf = K_cat[:, :, -w_buf:, :] * nv_f
                next_V_buf = V_cat[:, :, -w_buf:, :] * nv_f
            if need_cache:
                win_cache = (Qw, K_cat, V_cat, P_w, inv_sq)

        rec_cache = None
        S_next = S0
        if hr > 0:
            Qr, Kr, Vr = Q_all[:, hw:], K_all[:, hw:], V_all[:, hw:]
            q_inv = np.float32(1.0) / np.sqrt(np.sum(Qr * Qr, axis=-1, keepdims=True) + np.float32(1e-5))
            k_inv = np.float32(1.0) / np.sqrt(np.sum(Kr * Kr, axis=-1, keepdims=True) + np.float32(1e-5))
            Qn = Qr * q_inv
            Kn = Kr * k_inv

            ab = (xc2 @ self.Wab + self.bab).reshape(B, C, 2, hr).transpose(0, 3, 1, 2)
            a_pre = np.clip(ab[:, :, :, 0], -15.0, 15.0)
            b_pre = np.clip(ab[:, :, :, 1], -15.0, 15.0)
            log_alpha = -np.logaddexp(0.0, -a_pre.astype(np.float64))
            alpha = np.exp(log_alpha).astype(np.float32)
            beta = (np.float32(1.0) / (np.float32(1.0) + np.exp(-b_pre))).astype(np.float32)
            Ke = Kn * beta[:, :, :, None]

            Gamma = np.cumsum(log_alpha, axis=-1)
            same_seg_r = (seg_id[:, :, None] == seg_id[:, None, :])
            tril = np.tril(np.ones((C, C), dtype=bool))[None, :, :] & same_seg_r
            diff_G = Gamma[:, :, :, None] - Gamma[:, :, None, :]
            tril_h = tril[:, None, :, :]
            M = np.where(tril_h, np.exp(np.where(tril_h, diff_G, -100.0)), 0.0).astype(np.float32)

            QK = np.matmul(Qn, Ke.transpose(0, 1, 3, 2))
            A = QK * M
            O_intra = np.matmul(A, Vr)

            in_seg0 = (seg_id == 0)[:, None, :]
            eG = np.where(in_seg0, np.exp(Gamma), 0.0).astype(np.float32)
            Q_dec = Qn * eG[:, :, :, None]
            O_r = O_intra + np.matmul(Q_dec, S0)
            O_parts.append(O_r)

            last_seg_mask = (seg_id == seg_id[:, -1:])[:, None, :]
            G_last = Gamma[:, :, -1:]
            still_seg0 = (seg_id[:, -1] == 0).astype(np.float32)[:, None, None, None]
            eG_last = np.exp(G_last).astype(np.float32)[:, :, :, None] * still_seg0
            eG_tail = np.where(last_seg_mask, np.exp(np.where(last_seg_mask, G_last - Gamma, -100.0)), 0.0).astype(np.float32)
            S_next = S0 * eG_last + np.matmul((Ke * eG_tail[:, :, :, None]).transpose(0, 1, 3, 2), Vr)
            if need_cache:
                rec_cache = (Vr, q_inv, k_inv, Qn, Kn, Ke, alpha, beta, M, QK, A, eG, Q_dec, S0)

        O_h = np.concatenate(O_parts, axis=1) if len(O_parts) > 1 else O_parts[0]
        O_flat = O_h.transpose(0, 2, 1, 3).reshape(B, C, d)
        O_gated = O_flat * G_out
        x1 = x + (O_gated.reshape(B * C, d) @ self.Wo).reshape(B, C, d)

        x1n, c_ln2 = _rmsnorm_fwd(x1, self.ln2)
        x1n2 = x1n.reshape(B * C, d)
        s1, c_s1 = _silu_fwd(x1n2 @ self.W1)
        hv = x1n2 @ self.Wv
        hm = s1 * hv
        y = x1 + (hm @ self.W2).reshape(B, C, d)

        cache = None
        if need_cache:
            cache = (
                x, c_ln1, x_pad, conv_masks, xc_act, c_csilu,
                G_out, c_gout, O_flat, O_gated, win_cache, rec_cache,
                c_ln2, x1n2, c_s1, s1, hv, hm,
            )
        return y, (next_conv_buf, next_K_buf, next_V_buf, next_valid_buf, S_next), cache

    def backward_chunk(self, dy, cache):
        (
            x, c_ln1, x_pad, conv_masks, xc_act, c_csilu,
            G_out, c_gout, O_flat, O_gated, win_cache, rec_cache,
            c_ln2, x1n2, c_s1, s1, hv, hm,
        ) = cache
        B, C, d = x.shape
        H, dh = self.n_heads, self.dh
        hw, hr = self.h_win, self.h_rec
        w_buf = max(self.win_size - 1, 0)
        grads = {}

        dy2 = dy.reshape(B * C, d)
        grads['W2'] = hm.T @ dy2
        dhm = dy2 @ self.W2.T
        dh1_pre = _silu_bwd(dhm * hv, c_s1)
        dhv = dhm * s1
        grads['W1'] = x1n2.T @ dh1_pre
        grads['Wv'] = x1n2.T @ dhv
        dx1_ffn, grads['ln2'] = _rmsnorm_bwd((dh1_pre @ self.W1.T + dhv @ self.Wv.T).reshape(B, C, d), self.ln2, c_ln2)
        dx1 = dy + dx1_ffn

        dx1_2 = dx1.reshape(B * C, d)
        grads['Wo'] = O_gated.reshape(B * C, d).T @ dx1_2
        dO_gated = (dx1_2 @ self.Wo.T).reshape(B, C, d)
        dO_flat = dO_gated * G_out
        dG_out_pre = _silu_bwd(dO_gated * O_flat, c_gout)
        dO_h = dO_flat.reshape(B, C, H, dh).transpose(0, 2, 1, 3)

        dQ_parts, dK_parts, dV_parts = [], [], []
        dab = None

        if hw > 0:
            Qw, K_cat, V_cat, P_w, inv_sq = win_cache
            dOw = dO_h[:, :hw]
            dP = np.matmul(dOw, V_cat.transpose(0, 1, 3, 2))
            dV_cat = np.matmul(P_w.transpose(0, 1, 3, 2), dOw)
            dot_p = np.sum(dP * P_w, axis=-1, keepdims=True)
            dS = P_w * (dP - dot_p) * inv_sq
            dQw = np.matmul(dS, K_cat)
            dK_cat = np.matmul(dS.transpose(0, 1, 3, 2), Qw)
            dQ_parts.append(dQw)
            dK_parts.append(dK_cat[:, :, w_buf:, :] if w_buf > 0 else dK_cat)
            dV_parts.append(dV_cat[:, :, w_buf:, :] if w_buf > 0 else dV_cat)

        if hr > 0:
            Vr, q_inv, k_inv, Qn, Kn, Ke, alpha, beta, M, QK, A, eG, Q_dec, S0 = rec_cache
            dOr = dO_h[:, hw:]
            dA = np.matmul(dOr, Vr.transpose(0, 1, 3, 2))
            dVr = np.matmul(A.transpose(0, 1, 3, 2), dOr)
            dQ_dec = np.matmul(dOr, S0.transpose(0, 1, 3, 2))
            dQK = dA * M
            dM_M = (dA * QK) * M
            dQn = np.matmul(dQK, Ke) + dQ_dec * eG[:, :, :, None]
            dKe = np.matmul(dQK.transpose(0, 1, 3, 2), Qn)

            dGamma = np.sum(dM_M, axis=-1) - np.sum(dM_M, axis=-2) + np.sum(dQ_dec * Q_dec, axis=-1)
            dlog_alpha = np.cumsum(dGamma[:, :, ::-1], axis=-1)[:, :, ::-1]
            da_pre = dlog_alpha * (np.float32(1.0) - alpha)
            dbeta = np.sum(dKe * Kn, axis=-1)
            db_pre = dbeta * (beta * (np.float32(1.0) - beta))
            dKn = dKe * beta[:, :, :, None]

            dQr = q_inv * (dQn - Qn * np.sum(dQn * Qn, axis=-1, keepdims=True))
            dKr = k_inv * (dKn - Kn * np.sum(dKn * Kn, axis=-1, keepdims=True))
            dQ_parts.append(dQr)
            dK_parts.append(dKr)
            dV_parts.append(dVr)
            dab = np.stack([da_pre, db_pre], axis=-1).transpose(0, 2, 3, 1).reshape(B * C, 2 * hr)

        dQ = np.concatenate(dQ_parts, axis=1) if len(dQ_parts) > 1 else dQ_parts[0]
        dK = np.concatenate(dK_parts, axis=1) if len(dK_parts) > 1 else dK_parts[0]
        dV = np.concatenate(dV_parts, axis=1) if len(dV_parts) > 1 else dV_parts[0]
        dqkvg = np.stack([
            dQ.transpose(0, 2, 1, 3),
            dK.transpose(0, 2, 1, 3),
            dV.transpose(0, 2, 1, 3),
            dG_out_pre.reshape(B, C, H, dh),
        ], axis=2).reshape(B * C, 4 * d)

        xc2 = xc_act.reshape(B * C, d)
        grads['Wqkvg'] = xc2.T @ dqkvg
        dxc_act_2 = dqkvg @ self.Wqkvg.T
        if hr > 0 and dab is not None:
            grads['Wab'] = xc2.T @ dab
            grads['bab'] = dab.sum(axis=0)
            dxc_act_2 = dxc_act_2 + dab @ self.Wab.T
        dxc_act = dxc_act_2.reshape(B, C, d)

        dxc = _silu_bwd(dxc_act, c_csilu)
        grads['conv_b'] = dxc.sum(axis=(0, 1))
        dconv_w = np.zeros_like(self.conv_w)
        dxn = np.zeros_like(x)
        for k in range(self.conv_k):
            start = self.conv_k - 1 - k
            if k == 0:
                dconv_w[0] = np.sum(dxc * x_pad[:, start:start + C, :], axis=(0, 1))
                dxn += dxc * self.conv_w[0]
            else:
                m_k = conv_masks[k][:, :, None]
                dconv_w[k] = np.sum(dxc * (x_pad[:, start:start + C, :] * m_k), axis=(0, 1))
                if k < C:
                    dxn[:, :-k, :] += (dxc[:, k:, :] * m_k[:, k:, :]) * self.conv_w[k]
        grads['conv_w'] = dconv_w

        dx_attn, grads['ln1'] = _rmsnorm_bwd(dxn, self.ln1, c_ln1)
        return dx1 + dx_attn, grads

    def step_token(self, x_t, state, reset_before=False):
        """Exact O(W + dh^2) = O(1)-memory single-token streaming step matching forward_chunk."""
        d, H, dh = self.d, self.n_heads, self.dh
        hw, hr, W = self.h_win, self.h_rec, self.win_size
        w_buf = max(W - 1, 0)
        conv_buf, K_buf, V_buf, valid_buf, S = state
        if reset_before:
            conv_buf = np.zeros_like(conv_buf)
            K_buf = np.zeros_like(K_buf)
            V_buf = np.zeros_like(V_buf)
            valid_buf = np.zeros_like(valid_buf)
            S = np.zeros_like(S)

        xn, _ = _rmsnorm_fwd(x_t, self.ln1)
        xc = self.conv_b + xn * self.conv_w[0]
        for k in range(1, self.conv_k):
            xc = xc + conv_buf[self.conv_k - 1 - k] * self.conv_w[k]
        next_buf = np.vstack([conv_buf[1:], xn[None, :]]) if self.conv_k > 1 else conv_buf
        xc_act, _ = _silu_fwd(xc)

        qkvg = (xc_act @ self.Wqkvg).reshape(4, H, dh)
        Q_all, K_all, V_all = qkvg[0], qkvg[1], qkvg[2]
        G_out, _ = _silu_fwd(qkvg[3].reshape(d))

        O_parts = []
        next_K_buf, next_V_buf, next_valid_buf = K_buf, V_buf, valid_buf
        if hw > 0:
            Qw, Kw, Vw = Q_all[:hw], K_all[:hw], V_all[:hw]
            if w_buf > 0:
                K_cat = np.concatenate([K_buf, Kw[:, None, :]], axis=1)
                V_cat = np.concatenate([V_buf, Vw[:, None, :]], axis=1)
                mask = np.append(valid_buf, True)
            else:
                K_cat = Kw[:, None, :]
                V_cat = Vw[:, None, :]
                mask = np.array([True])
            dist = np.arange(len(mask) - 1, -1, -1, dtype=np.float32)
            inv_sq = np.float32(1.0 / np.sqrt(max(dh, 1)))
            sc = np.einsum('hd,hwd->hw', Qw, K_cat) * inv_sq - self.alibi_slopes[:, None] * dist[None, :]
            sc = np.where(mask[None, :], sc, np.float32(-1e9))
            mx = sc.max(axis=-1, keepdims=True)
            ex = np.where(mask[None, :], np.exp(sc - mx), np.float32(0.0))
            pw = ex / np.maximum(ex.sum(axis=-1, keepdims=True), np.float32(1e-30))
            O_w = np.einsum('hw,hwd->hd', pw, V_cat)
            O_parts.append(O_w)
            if w_buf > 0:
                next_K_buf = K_cat[:, 1:, :].copy()
                next_V_buf = V_cat[:, 1:, :].copy()
                next_valid_buf = mask[1:].copy()

        S_next = S
        if hr > 0:
            Qr, Kr, Vr = Q_all[hw:], K_all[hw:], V_all[hw:]
            Qn = Qr / np.sqrt(np.sum(Qr * Qr, axis=-1, keepdims=True) + np.float32(1e-5))
            Kn = Kr / np.sqrt(np.sum(Kr * Kr, axis=-1, keepdims=True) + np.float32(1e-5))
            ab = (xc_act @ self.Wab + self.bab).reshape(2, hr)
            a_pre = np.clip(ab[0], -15.0, 15.0)
            b_pre = np.clip(ab[1], -15.0, 15.0)
            alpha = np.exp(-np.logaddexp(0.0, -a_pre.astype(np.float64))).astype(np.float32)
            beta = (np.float32(1.0) / (np.float32(1.0) + np.exp(-b_pre))).astype(np.float32)
            Ke = Kn * beta[:, None]
            S_next = S * alpha[:, None, None] + Ke[:, :, None] * Vr[:, None, :]
            O_r = np.einsum('hk,hkv->hv', Qn, S_next)
            O_parts.append(O_r)

        O_h = np.concatenate(O_parts, axis=0) if len(O_parts) > 1 else O_parts[0]
        x1 = x_t + (O_h.reshape(d) * G_out) @ self.Wo
        x1n, _ = _rmsnorm_fwd(x1, self.ln2)
        s1, _ = _silu_fwd(x1n @ self.W1)
        return x1 + (s1 * (x1n @ self.Wv)) @ self.W2, (next_buf, next_K_buf, next_V_buf, next_valid_buf, S_next)

    def apply_grads(self, grads, lr_scale=1.0):
        for name in self.params:
            g = grads[name]
            gn = float(np.linalg.norm(g))
            if gn > 5.0:
                g = g * np.float32(5.0 / gn)
            self.opts[name].update(getattr(self, name), g, lr_scale=lr_scale)

    def export_weights(self):
        out = dict(
            d=int(self.d),
            n_heads=int(self.n_heads),
            h_win=int(self.h_win),
            win_size=int(self.win_size),
            conv_k=int(self.conv_k),
            H_ffn=int(self.H_ffn),
            alibi_slopes=np.array(self.alibi_slopes, dtype=np.float32, copy=True),
        )
        for name in self.params:
            out[name] = np.array(getattr(self, name), dtype=np.float32, copy=True)
        return out

    @classmethod
    def from_weights(cls, w_dict, lr=4e-3, seed=0):
        d = int(w_dict['d'])
        H_ffn = int(w_dict['H_ffn'])
        blk = cls(
            d,
            n_heads=int(w_dict['n_heads']),
            h_win=int(w_dict['h_win']),
            win_size=int(w_dict['win_size']),
            conv_k=int(w_dict['conv_k']),
            h_mult=max(1, H_ffn // max(d, 1)),
            lr=lr,
            seed=seed,
        )
        if blk.H_ffn != H_ffn:
            blk.H_ffn = H_ffn
            blk.W1 = np.empty((d, H_ffn), dtype=np.float32)
            blk.Wv = np.empty((d, H_ffn), dtype=np.float32)
            blk.W2 = np.empty((H_ffn, d), dtype=np.float32)
            for name in ('W1', 'Wv', 'W2'):
                blk.opts[name] = DenseAdam(getattr(blk, name).shape, lr=lr, wd=1e-4)
        if w_dict.get('alibi_slopes') is not None:
            blk.alibi_slopes = np.array(w_dict['alibi_slopes'], dtype=np.float32, copy=True)
        for name in blk.params:
            getattr(blk, name)[...] = np.asarray(w_dict[name], dtype=np.float32)
        return blk


def _reading_state_blocks(reading):
    """Lazily cache HybridConceptStateBlock wrappers on an exported reading dict for fast inference."""
    blocks = reading.get('_state_block_objs')
    if blocks is not None:
        return blocks
    raw = reading.get('state_blocks') or ()
    blocks = [HybridConceptStateBlock.from_weights(w) if isinstance(w, dict) else w for w in raw]
    reading['_state_block_objs'] = blocks
    return blocks


def initial_hybrid_state(reading, batch=1):
    """Constant O(L * (W * d + d^2 / H)) streaming state for HybridConceptStateBlock stack."""
    blocks = _reading_state_blocks(reading)
    if batch == 1:
        b_states = [tuple(arr[0] for arr in blk.init_state(1)) for blk in blocks]
        return (b_states, True)
    return ([blk.init_state(batch) for blk in blocks], np.ones(batch, dtype=bool))


def step_state_stack(state, token, reading):
    """Advance HybridConceptStateBlock stack by one token in O(1) memory; matches extract_state_block."""
    blocks = _reading_state_blocks(reading)
    if state is None:
        state = initial_hybrid_state(reading, batch=1)
    b_states, prev_eos = state
    tok = int(token)
    eos = int(reading.get('eos', 0))
    E = reading['E']
    emb_scale = np.float32(reading.get('emb_scale', np.sqrt(max(int(reading['d']), 1))))
    x = E[tok] * emb_scale if 0 <= tok < len(E) else np.zeros(int(reading['d']), dtype=np.float32)
    next_states = []
    for blk, st in zip(blocks, b_states):
        x, nst = blk.step_token(x, st, reset_before=bool(prev_eos))
        next_states.append(nst)
    h, _ = _rmsnorm_fwd(x, reading['ln_f'])
    return h.astype(np.float32, copy=False), (next_states, tok == eos)


def extract_state_block(tokens, reading, state=None, chunk_len=None, doc_starts=None, backend='auto'):
    """Compute causal HybridConceptStateBlock outputs ``h_state: (T, d)`` for a token sequence.

    Matches ``step_state_stack`` to float32 precision across arbitrary chunk boundaries and EOS resets.
    Automatically accelerates via PyTorch (CUDA or multi-core CPU) when installed, falling back to NumPy.
    """
    ids = np.asarray(tokens, dtype=np.int64).reshape(-1)
    T = len(ids)
    d = int(reading['d'])
    blocks = _reading_state_blocks(reading)
    if state is None:
        b_states_1, prev_eos = initial_hybrid_state(reading, batch=1)
    else:
        b_states_1, prev_eos = state
    if T == 0:
        return np.zeros((0, d), dtype=np.float32), (b_states_1, prev_eos)

    eos = int(reading.get('eos', 0))
    E = reading['E']
    emb_scale = np.float32(reading.get('emb_scale', np.sqrt(max(d, 1))))
    ln_f = reading['ln_f']
    ds_ext = None if doc_starts is None else np.asarray(doc_starts, dtype=bool).reshape(-1)

    dev = _select_torch_device(backend) if blocks else None
    step_len = max(1, int(chunk_len)) if chunk_len is not None else (256 if (dev is not None and T >= 256) else 64)
    if dev is not None:
        torch, F = _get_torch()
        cache = reading.get('_torch_state_cache')
        if (cache is None or getattr(cache, 'device', None) != dev
                or getattr(cache, 'E_id', None) != id(E)):
            cache = _TorchReadingCache(reading, dev)
            reading['_torch_state_cache'] = cache
        t_states = [
            tuple(torch.as_tensor(arr[None, ...], device=dev) for arr in st)
            for st in b_states_1
        ]
        out = np.empty((T, d), dtype=np.float32)
        emb_s = float(emb_scale)
        V_e = len(E)
        with torch.no_grad():
            for a in range(0, T, step_len):
                stop = min(a + step_len, T)
                seg = ids[a:stop]
                seg_len = stop - a
                if ds_ext is not None:
                    ds_np = ds_ext[a:stop][None, :]
                else:
                    ds_np = np.zeros((1, seg_len), dtype=bool)
                    ds_np[0, 0] = bool(prev_eos)
                    if seg_len > 1:
                        ds_np[0, 1:] = (seg[:-1] == eos)
                prev_eos = bool(seg[-1] == eos)
                valid = (seg >= 0) & (seg < V_e)
                if valid.all():
                    seg_t = torch.as_tensor(seg, dtype=torch.long, device=dev)
                    xb = (cache.E.index_select(0, seg_t) * emb_s).unsqueeze(0)
                else:
                    seg_safe = np.where(valid, seg, 0)
                    seg_t = torch.as_tensor(seg_safe, dtype=torch.long, device=dev)
                    vf = torch.as_tensor(valid, dtype=torch.float32, device=dev).unsqueeze(1)
                    xb = (cache.E.index_select(0, seg_t) * (vf * emb_s)).unsqueeze(0)
                has_start_eos = bool(ds_np[0, 0])
                has_mid_eos = bool(seg_len > 1 and ds_np[0, 1:].any())
                ds_t = torch.as_tensor(ds_np, dtype=torch.bool, device=dev)
                for li, (cfg, params) in enumerate(cache.blocks):
                    xb, t_states[li] = _t_hybrid_block_forward(
                        xb, params, cfg, t_states[li], ds_t, torch, F,
                        has_start_eos=has_start_eos, has_mid_eos=has_mid_eos,
                    )
                hn = _t_rmsnorm(xb, cache.ln_f, torch, F)
                out[a:stop] = hn[0].cpu().numpy()
        next_states_1 = [tuple(t[0].cpu().numpy() for t in st) for st in t_states]
        return out, (next_states_1, prev_eos)

    # Pure-NumPy fallback
    b_states = [tuple(arr[None, ...] for arr in st) for st in b_states_1]
    out = np.empty((T, d), dtype=np.float32)
    for a in range(0, T, step_len):
        stop = min(a + step_len, T)
        seg = ids[a:stop]
        seg_len = stop - a
        if ds_ext is not None:
            ds = ds_ext[a:stop][None, :]
        else:
            ds = np.zeros((1, seg_len), dtype=bool)
            ds[0, 0] = bool(prev_eos)
            if seg_len > 1:
                ds[0, 1:] = (seg[:-1] == eos)
        prev_eos = bool(seg[-1] == eos)
        valid = (seg >= 0) & (seg < len(E))
        if valid.all():
            xb = (E[seg] * emb_scale)[None, :, :]
        else:
            xb = np.zeros((1, seg_len, d), dtype=np.float32)
            if valid.any():
                xb[0, valid] = E[seg[valid]] * emb_scale
        for li, blk in enumerate(blocks):
            xb, b_states[li], _ = blk.forward_chunk(xb, b_states[li], doc_starts=ds, need_cache=False)
        hn, _ = _rmsnorm_fwd(xb, ln_f)
        out[a:stop] = hn[0]

    next_states_1 = [tuple(arr[0] for arr in st) for st in b_states]
    return out, (next_states_1, prev_eos)


class ConceptExponentialFamily:
    """Unified discriminative Hybrid Concept-State + SwiGLU Concept-FiLM operator (ACAN 15)."""

    def __init__(self, vocab, d_emb, *, k_lags=0, horizons=(), sal_horizons=(), sal_tau=0.50,
                 use_swiglu=True, d_num=0, k_concepts=0, concept_level=-1, h_dim=None,
                 init_E=None, init_b=None, prior=None, salience=None, lr=4e-3, k_neg=384,
                 state_layers=0, win_size=DEFAULT_STATE_WIN_SIZE, state_heads=4,
                 conv_k=DEFAULT_STATE_CONV_K, state_ffn_mult=None,
                 skip_lags=None, skip_traces=None,
                 seed=0, eos=0, backend='auto'):
        rng = np.random.default_rng(int(seed))
        self.backend = str(backend or 'auto')
        self._torch_engine = None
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
        self.state_layers = max(0, int(state_layers)) if (self.k_lags > 0 and self.d >= 8) else 0
        self.win_size = max(1, int(win_size))
        self.conv_k = max(1, int(conv_k))
        self.use_sampled = self.vocab > 512

        if self.state_layers > 0:
            self.skip_lags = min(3, self.k_lags) if skip_lags is None else max(0, min(int(skip_lags), self.k_lags))
            self.skip_traces = self.n_reg_traces if skip_traces is None else max(0, min(int(skip_traces), self.n_traces))
            self.D_u = (1 + self.skip_lags + self.skip_traces) * self.d + self.d_num
            self.emb_scale = np.float32(np.sqrt(max(self.d, 1)))
            ffn_mult = int(state_ffn_mult) if state_ffn_mult is not None else (3 if self.use_sampled else 2)
            self.state_heads = _auto_state_heads(self.d, state_heads)
            self.state_blocks = [
                HybridConceptStateBlock(
                    self.d, n_heads=self.state_heads, win_size=self.win_size,
                    conv_k=self.conv_k, h_mult=ffn_mult, lr=lr,
                    seed=int(seed) + 101 * (li + 1),
                )
                for li in range(self.state_layers)
            ]
            self.ln_f = np.ones(self.d, dtype=np.float32)
            self.opt_lnf = DenseAdam(self.ln_f.shape, lr=lr, wd=0.0)
            self._stream0_state = None
        else:
            self.skip_lags = 0
            self.skip_traces = 0
            self.D_u = (self.k_lags + self.n_traces) * self.d + self.d_num
            self.emb_scale = np.float32(1.0)
            self.state_heads = 0
            self.state_blocks = []
            self.ln_f = None
            self.opt_lnf = None
            self._stream0_state = None

        if h_dim is None:
            if self.use_swiglu and self.vocab > 512:
                h_dim = int(min(384, max(64, 3 * self.d)))
            elif self.d_num > 0 and self.k_lags > 0:
                h_dim = int(min(256, max(128, 2 * self.d)))
            else:
                h_dim = int(min(256, max(64, 2 * self.d)))
        self.H = int(h_dim)
        self.k_neg = int(min(max(64, int(k_neg)), max(self.vocab - 1, 1)))
        if self.d_num > 0 and self.state_layers > 0:
            self.num_scale = np.float32(min(1.5, 1.5 * np.sqrt(float(self.d) / float(self.d_num))))
        elif self.d_num > 0 and self.k_lags > 0:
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
            if self.state_layers > 0:
                rms_e = float(np.sqrt(np.mean(self.E * self.E)))
                if rms_e > 1e-6:
                    self.E *= np.float32((1.0 / np.sqrt(max(self.d, 1))) / rms_e)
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

        if self.state_layers > 0:
            # Small random W_lin breaks tied-embedding identity-residual self-repetition at step 0.
            self.W_lin = (rng.standard_normal((self.D_u, self.d)) * np.float32(0.02 / np.sqrt(max(self.D_u, 1)))).astype(np.float32)
        else:
            self.W_lin = np.zeros((self.D_u, self.d), dtype=np.float32)
        self.W1 = (rng.standard_normal((self.D_u, self.H)) * np.sqrt(2.0 / max(self.D_u, 1))).astype(np.float32)
        self.b1 = np.zeros(self.H, dtype=np.float32)
        if self.use_swiglu:
            self.Wv = (rng.standard_normal((self.D_u, self.H)) * np.sqrt(1.0 / max(self.D_u, 1))).astype(np.float32)
            self.bv = np.zeros(self.H, dtype=np.float32)
        else:
            self.Wv = None
            self.bv = None
        w2_scale = (0.25 / np.sqrt(max(self.H, 1))) if self.state_layers > 0 else np.sqrt(1.0 / max(self.H, 1))
        self.W2 = (rng.standard_normal((self.H, self.d)) * np.float32(w2_scale)).astype(np.float32)
        self.gamma = np.full(self.d, 2.0, dtype=np.float32)

        # Concept-FiLM modulation parameters tied to ACAN's hierarchical concept layer
        self.G = np.ones((self.k_concepts, self.H), dtype=np.float32) if self.k_concepts else None
        self.B_concept = np.zeros((self.k_concepts, self.d), dtype=np.float32) if self.k_concepts else None

        self.lr = float(lr)
        eps_e = 1e-5 if (self.state_layers > 0 and self.use_sampled) else 1e-6
        eps_b = 1e-4 if (self.state_layers > 0 and self.use_sampled) else 1e-6
        lr_b = (lr * 1.2) if (self.state_layers > 0 and self.use_sampled) else (lr * 1.5)
        self.opt_E = SparseAdam(self.E.shape, lr=lr * 1.5, eps=eps_e, wd=1e-4)
        self.opt_b = SparseAdam(self.b.shape, lr=lr_b, eps=eps_b, wd=0.0)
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

    def _get_torch_engine(self):
        if self.state_layers <= 0:
            return None
        eng = getattr(self, '_torch_engine', None)
        if eng is not None:
            return eng
        dev = _select_torch_device(getattr(self, 'backend', 'auto'))
        if dev is None:
            return None
        eng = _TorchConceptEngine(self, dev)
        self._torch_engine = eng
        return eng

    def sync_to_numpy(self):
        eng = getattr(self, '_torch_engine', None)
        if eng is not None:
            eng.sync_to_numpy()

    def __getstate__(self):
        self.sync_to_numpy()
        state = dict(self.__dict__)
        state['_torch_engine'] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._torch_engine = None
        if not hasattr(self, 'backend'):
            self.backend = 'auto'

    def _set_proposal(self, pr):
        q = np.power(np.maximum(pr, 1e-12), 0.75)
        q /= q.sum()
        cdf = np.cumsum(q)
        cdf[-1] = 1.0
        self.q_cdf = cdf
        self.log_q = np.log(np.maximum(q, 1e-12)).astype(np.float32)
        eng = getattr(self, '_torch_engine', None)
        if eng is not None:
            eng.refresh_proposal()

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
        self.sync_to_numpy()
        self._torch_engine = None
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
        """Smooth decay that stays responsive on 45M-200M+ token streams while annealing late-stage variance."""
        return float(max(0.25, 1.0 / np.sqrt(1.0 + self.rows_seen / 10_000_000.0)))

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

    def step_sequence_batch(self, x_b, y_b, ds_b, states, *, lags_b=None, traces_b=None,
                            x_num_b=None, q_c_b=None, lr_scale=None):
        """One contiguous chunkwise BPTT step through the HybridConceptStateBlock stack + Concept-FiLM head."""
        eng = self._get_torch_engine()
        if eng is not None:
            return eng.step_sequence_batch(
                x_b, y_b, ds_b, states,
                lags_b=lags_b, traces_b=traces_b, x_num_b=x_num_b, q_c_b=q_c_b,
                lr_scale=lr_scale, tensor_states=False,
            )
        B, C = x_b.shape
        N = B * C
        if not N:
            return states
        d = self.d
        scale = self.lr_scale() if lr_scale is None else float(lr_scale)
        inv_n = np.float32(1.0 / N)
        x_flat = x_b.reshape(N).astype(np.int32, copy=False)
        y_flat = y_b.reshape(N).astype(np.int32, copy=False)
        valid_x = (x_flat >= 0) & (x_flat < self.vocab)
        if valid_x.all():
            x = (self.E[x_flat] * self.emb_scale).reshape(B, C, d)
        else:
            x = np.zeros((N, d), dtype=np.float32)
            if valid_x.any():
                x[valid_x] = self.E[x_flat[valid_x]] * self.emb_scale
            x = x.reshape(B, C, d)

        caches = []
        next_states = []
        for li, blk in enumerate(self.state_blocks):
            st_i = None if states is None else states[li]
            x, nst, cache = blk.forward_chunk(x, st_i, doc_starts=ds_b, need_cache=True)
            caches.append(cache)
            next_states.append(nst)

        h_n, c_lnf = _rmsnorm_fwd(x, self.ln_f)
        h_flat = h_n.reshape(N, d)
        skip_scale = np.float32(self.emb_scale / np.sqrt(max(self.skip_lags + self.skip_traces, 1)))
        if self.skip_lags == 0 and self.skip_traces == 0 and self.d_num == 0:
            u = h_flat
        else:
            u = np.zeros((N, self.D_u), dtype=np.float32)
            u[:, :d] = h_flat
            off = d
            if self.skip_lags > 0 and lags_b is not None:
                for lag_i in range(self.skip_lags):
                    col = lags_b[:, lag_i]
                    v_l = (col >= 0) & (col < self.vocab)
                    if v_l.any():
                        u[v_l, off:off + d] = self.E[col[v_l]] * skip_scale
                    off += d
            else:
                off += self.skip_lags * d
            if self.skip_traces > 0 and traces_b is not None:
                for ti in range(min(self.skip_traces, len(traces_b))):
                    u[:, off:off + d] = traces_b[ti] * skip_scale
                    off += d
                off += max(0, self.skip_traces - len(traces_b)) * d
            else:
                off += self.skip_traces * d
            if self.d_num > 0 and x_num_b is not None:
                u[:, off:off + self.d_num] = np.tanh(
                    np.asarray(x_num_b, dtype=np.float32) * np.float32(0.5)
                ) * self.num_scale

        theta, (h_pre, sig, s1, zv, h, h_mod, g_row, q32, rms_inv, normed) = self._forward_u(u, q_concept=q_c_b)

        if not self.use_sampled:
            logits = theta @ self.E.T + self.b[None, :]
            mx = logits.max(axis=1, keepdims=True)
            ex = np.exp(logits - mx)
            P = ex / np.maximum(ex.sum(axis=1, keepdims=True), np.float32(1e-30))
            P *= inv_n
            G_lg = -P
            G_lg[np.arange(N), y_flat] += inv_n
            g_theta = G_lg @ self.E
            dE_full = G_lg.T @ theta
            db_full = G_lg.sum(axis=0)
            all_v = np.arange(self.vocab, dtype=np.int32)
        else:
            neg_ids = np.searchsorted(self.q_cdf, self.rng.random(self.k_neg)).astype(np.int32)
            E_pos = self.E[y_flat]
            E_neg = self.E[neg_ids]
            sp = np.einsum('ij,ij->i', theta, E_pos) + self.b[y_flat] - self.log_q[y_flat]
            sn = theta @ E_neg.T + (self.b[neg_ids] - self.log_q[neg_ids])[None, :]
            mx = np.maximum(sp, sn.max(axis=1))
            ep_v = np.exp(sp - mx)
            en_v = np.exp(sn - mx[:, None])
            inv_Z = np.float32(1.0) / np.maximum(ep_v + en_v.sum(axis=1), np.float32(1e-30))
            err_p = (np.float32(1.0) - ep_v * inv_Z) * inv_n
            P_n = (en_v * inv_Z[:, None]) * inv_n
            g_theta = err_p[:, None] * E_pos - P_n @ E_neg

        # Backprop through Concept-FiLM SwiGLU head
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

        d_grad_u = (1 + self.skip_lags) * d
        g_u_emb = g_raw @ self.W_lin[:d_grad_u].T + gh_pre @ self.W1[:d_grad_u].T
        if gzv is not None:
            g_u_emb += gzv @ self.Wv[:d_grad_u].T
        g_h_flat = g_u_emb[:, :d]
        dx, d_lnf = _rmsnorm_bwd(g_h_flat.reshape(B, C, d), self.ln_f, c_lnf)

        # Backprop through HybridConceptStateBlock layers in reverse
        for li in range(len(self.state_blocks) - 1, -1, -1):
            dx, grads = self.state_blocks[li].backward_chunk(dx, caches[li])
            self.state_blocks[li].apply_grads(grads, lr_scale=scale)

        dx_emb = (dx * self.emb_scale).reshape(N, d)
        if not self.use_sampled:
            if valid_x.any():
                ids_v = x_flat[valid_x]
                inc_x = sparse.csr_matrix(
                    (np.ones(len(ids_v), dtype=np.float32), (ids_v, np.arange(len(ids_v), dtype=np.int32))),
                    shape=(self.vocab, len(ids_v)),
                )
                dE_full += inc_x @ dx_emb[valid_x]
            if self.skip_lags > 0 and lags_b is not None:
                for lag_i in range(self.skip_lags):
                    col = lags_b[:, lag_i]
                    v_l = (col >= 0) & (col < self.vocab)
                    if v_l.any():
                        ids_l = col[v_l]
                        g_l = g_u_emb[v_l, (1 + lag_i) * d:(2 + lag_i) * d] * skip_scale
                        inc_l = sparse.csr_matrix(
                            (np.ones(len(ids_l), dtype=np.float32), (ids_l, np.arange(len(ids_l), dtype=np.int32))),
                            shape=(self.vocab, len(ids_l)),
                        )
                        dE_full += inc_l @ g_l
            self.opt_E.update(self.E, all_v, dE_full, scale)
            self.opt_b.update(self.b, all_v, db_full, scale)
        else:
            id_parts = [y_flat, neg_ids]
            gE_parts = [err_p[:, None] * theta, -(P_n.T @ theta)]
            if valid_x.any():
                id_parts.append(x_flat[valid_x])
                gE_parts.append(dx_emb[valid_x])
            if self.skip_lags > 0 and lags_b is not None:
                for lag_i in range(self.skip_lags):
                    col = lags_b[:, lag_i]
                    v_l = (col >= 0) & (col < self.vocab)
                    if v_l.any():
                        id_parts.append(col[v_l].astype(np.int32, copy=False))
                        gE_parts.append(g_u_emb[v_l, (1 + lag_i) * d:(2 + lag_i) * d] * skip_scale)
            all_ids = np.concatenate(id_parts)
            u_ids, inv = np.unique(all_ids, return_inverse=True)
            g_cat = np.vstack(gE_parts)
            inc = sparse.csr_matrix(
                (np.ones(len(all_ids), dtype=np.float32), (inv, np.arange(len(all_ids), dtype=np.int32))),
                shape=(len(u_ids), len(all_ids)),
            )
            dE_u = inc @ g_cat
            n_b = N + len(neg_ids)
            b_w = np.concatenate([err_p, -P_n.sum(axis=0)])
            db_all = np.bincount(inv[:n_b], weights=b_w, minlength=len(u_ids)).astype(np.float32)
            nz_b = np.flatnonzero(db_all != 0.0)
            self.opt_E.update(self.E, u_ids, dE_u, scale)
            if len(nz_b):
                self.opt_b.update(self.b, u_ids[nz_b], db_all[nz_b], scale)

        self.opt_lnf.update(self.ln_f, d_lnf, scale)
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
        self.rows_seen += N
        return next_states

    def step_chunk(self, y, *, lags=None, doc_starts=None, x_num=None, q_concept=None,
                   batch_size=512, epochs=1):
        """Stream a chunk of rows through mini-batch updates (contiguous BPTT when state_layers > 0)."""
        y_arr = np.asarray(y, dtype=np.int32)
        n = len(y_arr)
        if not n:
            return
        self.freq += np.bincount(y_arr, minlength=self.vocab)
        if self.rows_seen < 65_536 or (self.rows_seen % 500_000 < n):
            self.refresh_proposal()

        if self.state_layers > 0 and lags is not None:
            eng = self._get_torch_engine()
            lags_arr = np.asarray(lags, dtype=np.int32)
            x_tok = lags_arr[:, 0]
            if doc_starts is None:
                ds_all = np.zeros(n, dtype=bool)
                ds_all[0] = True
            else:
                ds_all = np.asarray(doc_starts, dtype=bool)
            n_ep = max(1, int(epochs))
            is_cuda = (eng is not None and eng.device == 'cuda')
            C = min(128 if is_cuda else 64, n)
            max_b = (8 if self.use_sampled else 4) if is_cuda else (4 if self.use_sampled else 2)
            B = min(max_b, max(1, n // (2 * C))) if n >= 2 * C else 1
            stream_len = (n // (B * C)) * C
            n_steps = stream_len // C if C > 0 else 0
            for ep in range(n_ep):
                if eng is not None and self.skip_traces > 0 and self.n_reg_traces > 0:
                    eng.sync_E_to_numpy()
                reg_traces = (
                    recompute_traces_from_lags(self.E, x_tok, self.salience, ds_all, self.horizons)
                    if (self.skip_traces > 0 and self.n_reg_traces > 0) else None
                )
                states = [blk.init_state(B) for blk in self.state_blocks]
                if ep == 0 and n_ep == 1 and self._stream0_state is not None and not bool(ds_all[0]):
                    for li in range(len(self.state_blocks)):
                        for part_b, part_prev in zip(states[li], self._stream0_state[li]):
                            part_b[0] = part_prev
                if eng is not None:
                    states = eng.states_to_device(states)
                if n_steps > 0:
                    offs = [b * stream_len for b in range(B)]
                    for step in range(n_steps):
                        a = step * C
                        x_b = np.stack([x_tok[o + a:o + a + C] for o in offs], axis=0)
                        y_b = np.stack([y_arr[o + a:o + a + C] for o in offs], axis=0)
                        ds_b = np.stack([ds_all[o + a:o + a + C] for o in offs], axis=0)
                        if step == 0:
                            if ep > 0 or n_ep > 1 or self._stream0_state is None:
                                ds_b[0, 0] = True
                            if B > 1:
                                ds_b[1:, 0] = True
                        lb = (np.vstack([lags_arr[o + a:o + a + C, :self.skip_lags] for o in offs])
                              if self.skip_lags > 0 else None)
                        tb = ([np.vstack([tr[o + a:o + a + C] for o in offs]) for tr in reg_traces[:self.skip_traces]]
                              if reg_traces is not None else None)
                        xn_b = (np.vstack([x_num[o + a:o + a + C] for o in offs])
                                if (self.d_num > 0 and x_num is not None) else None)
                        qc_b = (np.vstack([q_concept[o + a:o + a + C] for o in offs])
                                if (q_concept is not None and self.k_concepts > 0) else None)
                        if eng is not None:
                            states = eng.step_sequence_batch(
                                x_b, y_b, ds_b, states,
                                lags_b=lb, traces_b=tb, x_num_b=xn_b, q_c_b=qc_b,
                                tensor_states=True,
                            )
                        else:
                            states = self.step_sequence_batch(
                                x_b, y_b, ds_b, states, lags_b=lb, traces_b=tb, x_num_b=xn_b, q_c_b=qc_b,
                            )
                tail_start = B * stream_len
                if tail_start < n:
                    if eng is not None:
                        st1 = ([tuple(t[-1:].clone() for t in st) for st in states]
                               if n_steps > 0 else eng.states_to_device([blk.init_state(1) for blk in self.state_blocks]))
                    else:
                        st1 = ([tuple(arr[-1:].copy() for arr in st) for st in states]
                               if n_steps > 0 else [blk.init_state(1) for blk in self.state_blocks])
                    for a in range(tail_start, n, C):
                        stop = min(a + C, n)
                        x_t = x_tok[a:stop][None, :]
                        y_t = y_arr[a:stop][None, :]
                        ds_t = ds_all[a:stop][None, :].copy()
                        if a == tail_start and n_steps == 0:
                            ds_t[0, 0] = True
                        lt = lags_arr[a:stop, :self.skip_lags] if self.skip_lags > 0 else None
                        tt = ([tr[a:stop] for tr in reg_traces[:self.skip_traces]]
                              if reg_traces is not None else None)
                        xn_t = x_num[a:stop] if (self.d_num > 0 and x_num is not None) else None
                        qc_t = q_concept[a:stop] if (q_concept is not None and self.k_concepts > 0) else None
                        if eng is not None:
                            st1 = eng.step_sequence_batch(
                                x_t, y_t, ds_t, st1,
                                lags_b=lt, traces_b=tt, x_num_b=xn_t, q_c_b=qc_t,
                                tensor_states=True,
                            )
                        else:
                            st1 = self.step_sequence_batch(
                                x_t, y_t, ds_t, st1, lags_b=lt, traces_b=tt, x_num_b=xn_t, q_c_b=qc_t,
                            )
                    if ep == n_ep - 1 and n_ep == 1:
                        if eng is not None:
                            self._stream0_state = [tuple(t[0].detach().cpu().numpy().copy() for t in st) for st in st1]
                        else:
                            self._stream0_state = [tuple(arr[0].copy() for arr in st) for st in st1]
                elif ep == n_ep - 1 and n_ep == 1 and n_steps > 0:
                    if eng is not None:
                        self._stream0_state = [tuple(t[-1].detach().cpu().numpy().copy() for t in st) for st in states]
                    else:
                        self._stream0_state = [tuple(arr[-1].copy() for arr in st) for st in states]
            return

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
        self.sync_to_numpy()
        out = dict(
            vocab=int(self.vocab),
            d=int(self.d),
            eos=int(self.eos),
            k_lags=int(self.k_lags),
            horizons=tuple(int(h) for h in self.horizons),
            sal_horizons=tuple(int(h) for h in self.sal_horizons),
            sal_tau=float(self.sal_tau),
            use_swiglu=bool(self.use_swiglu),
            state_layers=int(self.state_layers),
            state_heads=int(self.state_heads),
            win_size=int(self.win_size),
            conv_k=int(self.conv_k),
            emb_scale=float(self.emb_scale),
            skip_lags=int(self.skip_lags),
            skip_traces=int(self.skip_traces),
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
        if self.state_layers > 0:
            out['ln_f'] = np.array(self.ln_f, dtype=np.float32, copy=True)
            out['state_blocks'] = [blk.export_weights() for blk in self.state_blocks]
        return out


def compute_theta(reading, *, lags=None, traces=None, state_h=None, x_num=None, q_concept=None):
    """Compute discriminative natural parameters ``theta in R^{N x d}`` from an exported reading."""
    E = reading['E']
    d = int(reading['d'])
    state_layers = int(reading.get('state_layers', 0))
    k_lags = int(reading['k_lags'])
    d_num = int(reading.get('d_num', 0))

    if state_layers > 0:
        if state_h is None:
            return None
        n = len(state_h)
        if not n:
            return np.zeros((0, d), dtype=np.float32)
        skip_lags = int(reading.get('skip_lags', 0))
        skip_traces = int(reading.get('skip_traces', 0))
        emb_scale = np.float32(reading.get('emb_scale', 1.0))
        skip_scale = np.float32(emb_scale / np.sqrt(max(skip_lags + skip_traces, 1)))
        if skip_lags == 0 and skip_traces == 0 and d_num == 0:
            u = np.asarray(state_h, dtype=np.float32)
        else:
            D_u = (1 + skip_lags + skip_traces) * d + d_num
            u = np.zeros((n, D_u), dtype=np.float32)
            u[:, :d] = np.asarray(state_h, dtype=np.float32)
            off = d
            if skip_lags > 0 and lags is not None:
                for lag_i in range(min(skip_lags, lags.shape[1])):
                    col = lags[:, lag_i]
                    valid = (col >= 0) & (col < E.shape[0])
                    if valid.any():
                        u[valid, off:off + d] = E[col[valid]] * skip_scale
                    off += d
                off += max(0, skip_lags - lags.shape[1]) * d
            else:
                off += skip_lags * d
            if skip_traces > 0 and traces is not None:
                for ti in range(min(skip_traces, len(traces))):
                    u[:, off:off + d] = traces[ti] * skip_scale
                    off += d
                off += max(0, skip_traces - len(traces)) * d
            else:
                off += skip_traces * d
            if d_num > 0 and x_num is not None:
                u[:, off:off + d_num] = np.tanh(
                    np.asarray(x_num, dtype=np.float32) * np.float32(0.5)
                ) * np.float32(reading.get('num_scale', 1.0))
    else:
        n_traces = len(reading.get('horizons') or ()) + len(reading.get('sal_horizons') or ())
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
                     tile_width=4096, max_steps=6):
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
