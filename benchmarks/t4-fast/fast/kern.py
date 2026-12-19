"""Triton kernels for the Skim T4 decoder (no tensor-core dots, so they also run on sm_75)."""
import os
import torch
import triton
import triton.language as tl


@triton.jit
def _add_rms(x_ptr, y_ptr, h_ptr, N, eps, HAS_Y: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=m, other=0.0)
    if HAS_Y:
        y = tl.load(y_ptr + row * N + offs, mask=m, other=0.0)
        x = (x.to(tl.float32) + y.to(tl.float32)).to(tl.float16)
        tl.store(x_ptr + row * N + offs, x, mask=m)
    xf = x.to(tl.float32)
    var = tl.sum(xf * xf, 0) / N
    h = xf * tl.rsqrt(var + eps)
    tl.store(h_ptr + row * N + offs, h.to(tl.float16), mask=m)


def add_rms(x, y, h, eps):
    """x += y (if y is not None), h = rms(x). x, y, h [B, N] fp16 contiguous."""
    B, N = x.shape
    _add_rms[(B,)](x, y if y is not None else x, h, N, eps, HAS_Y=y is not None,
                   BLOCK=triton.next_power_of_2(N), num_warps=4)


@triton.jit
def _qkv_post(qkv_ptr, qn_ptr, kn_ptr, cos_ptr, sin_ptr, pos_ptr, q_ptr, kc_ptr, vc_ptr,
              s_kb, s_kh, s_ks, eps, NH: tl.constexpr, NKV: tl.constexpr, D: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    pos = tl.load(pos_ptr)
    d = tl.arange(0, D)
    base = qkv_ptr + b * (NH + 2 * NKV) * D + h * D
    x = tl.load(base + d).to(tl.float32)
    if h < NH + NKV:
        var = tl.sum(x * x, 0) / D
        xn = (x * tl.rsqrt(var + eps)).to(tl.float16).to(tl.float32)
        if h < NH:
            w = tl.load(qn_ptr + d).to(tl.float32)
        else:
            w = tl.load(kn_ptr + d).to(tl.float32)
        xn = (xn * w).to(tl.float16).to(tl.float32)
        # rotate_half partner: for d < D/2 it is -x[d + D/2], else x[d - D/2]
        pd = (d + D // 2) % D
        xp = tl.load(base + pd).to(tl.float32)
        var2 = var  # same row norm
        xpn = (xp * tl.rsqrt(var2 + eps)).to(tl.float16).to(tl.float32)
        if h < NH:
            wp = tl.load(qn_ptr + pd).to(tl.float32)
        else:
            wp = tl.load(kn_ptr + pd).to(tl.float32)
        xpn = (xpn * wp).to(tl.float16).to(tl.float32)
        sign = tl.where(d < D // 2, -1.0, 1.0)
        c = tl.load(cos_ptr + pos * D + d).to(tl.float32)
        s = tl.load(sin_ptr + pos * D + d).to(tl.float32)
        out = xn * c + sign * xpn * s
        if h < NH:
            tl.store(q_ptr + (b * NH + h) * D + d, out.to(tl.float16))
        else:
            tl.store(kc_ptr + b * s_kb + (h - NH) * s_kh + pos * s_ks + d, out.to(tl.float16))
    else:
        tl.store(vc_ptr + b * s_kb + (h - NH - NKV) * s_kh + pos * s_ks + d, x.to(tl.float16))


def qkv_post(qkv, qn, kn, cos, sin, pos, q, kc, vc, eps, nh, nkv, d):
    B = qkv.shape[0]
    _qkv_post[(B, nh + 2 * nkv)](qkv, qn, kn, cos, sin, pos, q, kc, vc, kc.stride(0), kc.stride(1), kc.stride(2),
                                eps, NH=nh, NKV=nkv, D=d, num_warps=1)


@triton.jit
def _attn_self(q_ptr, kc_ptr, vc_ptr, pos_ptr, o_ptr, s_kb, s_kh, s_ks, scale,
               NH: tl.constexpr, NKV: tl.constexpr, D: tl.constexpr, BS: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    kvh = h // (NH // NKV)
    pos = tl.load(pos_ptr)
    d = tl.arange(0, D)
    q = tl.load(q_ptr + (b * NH + h) * D + d).to(tl.float32) * scale
    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)
    kb = kc_ptr + b * s_kb + kvh * s_kh
    vb = vc_ptr + b * s_kb + kvh * s_kh
    for start in range(0, pos + 1, BS):
        s = start + tl.arange(0, BS)
        msk = s <= pos
        k = tl.load(kb + s[:, None] * s_ks + d[None, :], mask=msk[:, None], other=0.0).to(tl.float32)
        sc = tl.sum(k * q[None, :], 1)
        sc = tl.where(msk, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new)
        v = tl.load(vb + s[:, None] * s_ks + d[None, :], mask=msk[:, None], other=0.0).to(tl.float32)
        l_i = l_i * alpha + tl.sum(p, 0)
        acc = acc * alpha + tl.sum(p[:, None] * v, 0)
        m_i = m_new
    tl.store(o_ptr + b * NH * D + h * D + d, (acc / l_i).to(tl.float16))


def attn_self(q, kc, vc, pos, o, nh, nkv, d, scale):
    B = q.shape[0]
    _attn_self[(B, nh)](q, kc, vc, pos, o, kc.stride(0), kc.stride(1), kc.stride(2), scale,
                        NH=nh, NKV=nkv, D=d, BS=32, num_warps=2)


@triton.jit
def _attn_cross(cq_ptr, cqn_ptr, kv_ptr, off_ptr, len_ptr, o_ptr, s_t, k_off, v_off, eps, scale,
                NH: tl.constexpr, D: tl.constexpr, BS: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, D)
    x = tl.load(cq_ptr + b * NH * D + h * D + d).to(tl.float32)
    var = tl.sum(x * x, 0) / D
    q = (x * tl.rsqrt(var + eps)).to(tl.float16).to(tl.float32)
    q = (q * tl.load(cqn_ptr + d).to(tl.float32)).to(tl.float16).to(tl.float32) * scale
    off = tl.load(off_ptr + b)
    n = tl.load(len_ptr + b)
    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)
    for start in range(0, n, BS):
        t = start + tl.arange(0, BS)
        msk = t < n
        rows = (off + t).to(tl.int64) * s_t
        k = tl.load(kv_ptr + rows[:, None] + k_off + h * D + d[None, :], mask=msk[:, None], other=0.0).to(tl.float32)
        sc = tl.sum(k * q[None, :], 1)
        sc = tl.where(msk, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new)
        v = tl.load(kv_ptr + rows[:, None] + v_off + h * D + d[None, :], mask=msk[:, None], other=0.0).to(tl.float32)
        l_i = l_i * alpha + tl.sum(p, 0)
        acc = acc * alpha + tl.sum(p[:, None] * v, 0)
        m_i = m_new
    tl.store(o_ptr + b * NH * D + h * D + d, (acc / l_i).to(tl.float16))


XBS, XW = int(os.environ.get("SKIM_XBS", "32")), int(os.environ.get("SKIM_XW", "2"))


def attn_cross(cq, cqn, kv, layer, off, ln, o, eps, scale, nh, d):
    """kv [N, L, 2, nh, d] packed (K already normed). off/ln [B] int32."""
    B = cq.shape[0]
    s_t = kv.stride(0)
    k_off = layer * 2 * nh * d
    _attn_cross[(B, nh)](cq, cqn, kv, off, ln, o, s_t, k_off, k_off + nh * d, eps, scale,
                         NH=nh, D=d, BS=XBS, num_warps=XW)


@triton.jit
def _swiglu(gu_ptr, out_ptr, F, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = col < F
    g = tl.load(gu_ptr + row * 2 * F + col, mask=m, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + row * 2 * F + F + col, mask=m, other=0.0).to(tl.float32)
    s = (g / (1.0 + tl.exp(-g))).to(tl.float16).to(tl.float32)
    tl.store(out_ptr + row * F + col, (s * u).to(tl.float16), mask=m)


def swiglu(gu, out):
    B, F2 = gu.shape
    F = F2 // 2
    _swiglu[(B, triton.cdiv(F, 1024))](gu, out, F, BLOCK=1024, num_warps=4)


@triton.jit
def _greedy_head(z_ptr, V, act_ptr, tot_ptr, cnt_ptr, toks_ptr, s_tok, pos_ptr, P, emb_ptr, x_ptr,
                 PAD: tl.constexpr, EOS: tl.constexpr, D: tl.constexpr, BV: tl.constexpr):
    b = tl.program_id(0)
    m = float("-inf")
    s = 0.0
    am = 0
    for start in range(0, V, BV):
        offs = start + tl.arange(0, BV)
        z = tl.load(z_ptr + b * V + offs, mask=offs < V, other=float("-inf")).to(tl.float32)
        bm = tl.max(z, 0)
        bi = tl.argmax(z, 0)
        m_new = tl.maximum(m, bm)
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(z - m_new), 0)
        am = tl.where(bm > m, start + bi, am)
        m = m_new
    lse = m + tl.log(s)
    act = tl.load(act_ptr + b)
    tok = tl.where(act != 0, am, PAD)
    zt = tl.load(z_ptr + b * V + tok).to(tl.float32)
    lp = zt - lse
    take = (act != 0) & (tok != PAD)
    tl.store(tot_ptr + b, tl.load(tot_ptr + b) + tl.where(take, lp, 0.0))
    tl.store(cnt_ptr + b, tl.load(cnt_ptr + b) + tl.where(take, 1.0, 0.0))
    tl.store(act_ptr + b, tl.where((act != 0) & (tok != EOS), 1, 0).to(tl.int8))
    pos = tl.load(pos_ptr)
    tl.store(toks_ptr + b * s_tok + (pos - P + 1), tok)
    d = tl.arange(0, D)
    tl.store(x_ptr + b * D + d, tl.load(emb_ptr + tok * D + d))


def greedy_head(z, act, tot, cnt, toks, pos, P, emb, x, pad, eos):
    B, V = z.shape
    _greedy_head[(B,)](z, V, act, tot, cnt, toks, toks.stride(0), pos, P, emb, x,
                       PAD=pad, EOS=eos, D=emb.shape[1], BV=2048, num_warps=8)


@triton.jit
def _force_emb(prompt_ptr, pos_ptr, emb_ptr, x_ptr, D: tl.constexpr):
    b = tl.program_id(0)
    pos = tl.load(pos_ptr)
    tok = tl.load(prompt_ptr + pos + 1)
    d = tl.arange(0, D)
    tl.store(x_ptr + b * D + d, tl.load(emb_ptr + tok * D + d))


def force_emb(prompt, pos, emb, x):
    _force_emb[(x.shape[0],)](prompt, pos, emb, x, D=emb.shape[1], num_warps=4)


@triton.jit
def _rms_heads_inplace(x_ptr, w_ptr, s_row, col0, eps, D: tl.constexpr):
    r = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, D)
    p = x_ptr + r.to(tl.int64) * s_row + col0 + h * D + d
    x = tl.load(p).to(tl.float32)
    var = tl.sum(x * x, 0) / D
    xn = (x * tl.rsqrt(var + eps)).to(tl.float16).to(tl.float32)
    tl.store(p, (xn * tl.load(w_ptr + d).to(tl.float32)).to(tl.float16))


def rms_heads_inplace(x, w, col0, nh, d, eps):
    """x [N, C] fp16; normalize columns col0 + h*d .. per head, times w [d]."""
    N = x.shape[0]
    if N:
        _rms_heads_inplace[(N, nh)](x, w, x.stride(0), col0, eps, D=d, num_warps=1)


@triton.jit
def _gather_kv(src_ptr, dst_ptr, idx_ptr, pos_ptr, s_st, s_dt, s_r, s_h, s_s,
               NKV: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, IDENT: tl.constexpr):
    r = tl.program_id(0)
    th = tl.program_id(1)
    t = th // NKV
    h = th % NKV
    if IDENT:
        sr = r
    else:
        sr = tl.load(idx_ptr + r)
    pos = tl.load(pos_ptr)
    d = tl.arange(0, D)
    sb = src_ptr + t.to(tl.int64) * s_st + sr.to(tl.int64) * s_r + h * s_h
    db = dst_ptr + t.to(tl.int64) * s_dt + r.to(tl.int64) * s_r + h * s_h
    for start in range(0, pos + 1, BS):
        s = start + tl.arange(0, BS)
        m = (s <= pos)[:, None]
        v = tl.load(sb + s[:, None] * s_s + d[None, :], mask=m)
        tl.store(db + s[:, None] * s_s + d[None, :], v, mask=m)


def gather_kv(cache, scratch, idx, pos, B):
    """cache [T, R, nkv, S, d], scratch [T, Rb, nkv, S, d]: cache[:, r] = cache[:, idx[r]] for r < B, slots <= pos."""
    T, _, nkv, S, d = cache.shape
    st, sr, sh, ss = cache.stride(0), cache.stride(1), cache.stride(2), cache.stride(3)
    assert scratch.stride(1) == sr and scratch.stride(2) == sh and scratch.stride(3) == ss
    _gather_kv[(B, T * nkv)](cache, scratch, idx, pos, st, scratch.stride(0), sr, sh, ss, NKV=nkv, D=d, BS=32,
                             IDENT=False, num_warps=4)
    _gather_kv[(B, T * nkv)](scratch, cache, idx, pos, scratch.stride(0), st, sr, sh, ss, NKV=nkv, D=d, BS=32,
                             IDENT=True, num_warps=4)
