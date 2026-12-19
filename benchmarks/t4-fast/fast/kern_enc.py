"""Triton kernels for the packed (padding-free) Skim encoder on sm_75. GEMMs stay in cuBLAS."""
import torch
import triton
import triton.language as tl


@triton.jit
def _silu(v):
    return v / (1.0 + tl.exp(-v))


# ---------------------------------------------------------------- subsampler
@triton.jit
def _sub_conv01(x_ptr, w0_ptr, b0_ptr, w1_ptr, b1_ptr, len2_ptr, len4_ptr, out_ptr, T0, T2, T4,
                F0: tl.constexpr, F2: tl.constexpr, F4: tl.constexpr, C: tl.constexpr, BC: tl.constexpr):
    """conv0 (1->C, 3x3, s2) + mask + SiLU + depthwise 3x3 s2 + mask. x [B, T0, F0]; out [B, T4, F4, C]."""
    pid = tl.program_id(0)
    cb = tl.program_id(1)
    b = pid // T4
    t4 = pid % T4
    f4 = tl.arange(0, F4)
    c = cb * BC + tl.arange(0, BC)
    len2 = tl.load(len2_ptr + b)
    len4 = tl.load(len4_ptr + b)
    b0 = tl.load(b0_ptr + c).to(tl.float32)
    acc = tl.zeros([F4, BC], dtype=tl.float32)
    xb = x_ptr + b.to(tl.int64) * T0 * F0
    for i in tl.static_range(3):
        t2 = 2 * t4 - 1 + i
        tv = (t2 >= 0) & (t2 < T2) & (t2 < len2)
        for j in tl.static_range(3):
            f2 = 2 * f4 - 1 + j
            fv = (f2 >= 0) & (f2 < F2)
            v = tl.zeros([F4, BC], dtype=tl.float32) + b0[None, :]
            for p in tl.static_range(3):
                t0 = 2 * t2 - 1 + p
                for q in tl.static_range(3):
                    f0 = 2 * f2 - 1 + q
                    m = (t0 >= 0) & (t0 < T0) & (f0 >= 0) & (f0 < F0)
                    xv = tl.load(xb + t0 * F0 + f0, mask=m, other=0.0).to(tl.float32)
                    w = tl.load(w0_ptr + c * 9 + p * 3 + q).to(tl.float32)
                    v += xv[:, None] * w[None, :]
            s = tl.where(tv & fv[:, None], _silu(v), 0.0)
            w1 = tl.load(w1_ptr + c * 9 + i * 3 + j).to(tl.float32)
            acc += s * w1[None, :]
    out = acc + tl.load(b1_ptr + c).to(tl.float32)[None, :]
    out = tl.where(t4 < len4, out, 0.0)
    tl.store(out_ptr + (pid.to(tl.int64) * F4 + f4[:, None]) * C + c[None, :], out.to(tl.float16))


def sub_conv01(x, w0, b0, w1, b1, len2, len4, T2, T4):
    B, T0, F0 = x.shape
    C = w0.shape[0]
    out = torch.empty(B, T4, F0 // 4, C, device=x.device, dtype=torch.float16)
    _sub_conv01[(B * T4, C // 64)](x, w0, b0, w1, b1, len2, len4, out, T0, T2, T4, F0=F0, F2=F0 // 2, F4=F0 // 4,
                                   C=C, BC=64, num_warps=4)
    return out


@triton.jit
def _sub_dw(y_ptr, w_ptr, b_ptr, lin_ptr, lout_ptr, out_ptr, Ti, To, Fi: tl.constexpr, Fo: tl.constexpr,
            C: tl.constexpr, BC: tl.constexpr):
    """SiLU(mask(y)) -> depthwise 3x3 s2 -> mask. y [B, Ti, Fi, C] pre-activation; out [B, To, Fo, C]."""
    pid = tl.program_id(0)
    cb = tl.program_id(1)
    b = pid // To
    t = pid % To
    f = tl.arange(0, Fo)
    c = cb * BC + tl.arange(0, BC)
    li = tl.load(lin_ptr + b)
    lo = tl.load(lout_ptr + b)
    acc = tl.zeros([Fo, BC], dtype=tl.float32)
    for i in tl.static_range(3):
        ti = 2 * t - 1 + i
        tv = (ti >= 0) & (ti < Ti) & (ti < li)
        for j in tl.static_range(3):
            fi = 2 * f - 1 + j
            m = tv & (fi >= 0)[:, None] & (fi < Fi)[:, None] & (c < C)[None, :]
            v = tl.load(y_ptr + ((b * Ti + ti).to(tl.int64) * Fi + fi[:, None]) * C + c[None, :], mask=m,
                        other=0.0).to(tl.float32)
            s = tl.where(m, _silu(v), 0.0)
            acc += s * tl.load(w_ptr + c * 9 + i * 3 + j).to(tl.float32)[None, :]
    out = acc + tl.load(b_ptr + c).to(tl.float32)[None, :]
    out = tl.where(t < lo, out, 0.0)
    tl.store(out_ptr + (pid.to(tl.int64) * Fo + f[:, None]) * C + c[None, :], out.to(tl.float16))


def sub_dw(y, w, b, lin, lout, To):
    B, Ti, Fi, C = y.shape
    out = torch.empty(B, To, Fi // 2, C, device=y.device, dtype=torch.float16)
    _sub_dw[(B * To, C // 64)](y, w, b, lin, lout, out, Ti, To, Fi=Fi, Fo=Fi // 2, C=C, BC=64, num_warps=4)
    return out


@triton.jit
def _gather_silu(z_ptr, idx_ptr, out_ptr, W, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    cb = tl.program_id(1)
    src = tl.load(idx_ptr + r).to(tl.int64)
    c = cb * BLOCK + tl.arange(0, BLOCK)
    m = c < W
    v = tl.load(z_ptr + src * W + c, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + r.to(tl.int64) * W + c, _silu(v).to(tl.float16), mask=m)


def gather_silu(z, idx):
    """out[r] = silu(z[idx[r]]). z [R, W] fp16."""
    W = z.shape[1]
    out = torch.empty(idx.numel(), W, device=z.device, dtype=torch.float16)
    _gather_silu[(idx.numel(), triton.cdiv(W, 1024))](z, idx, out, W, BLOCK=1024, num_warps=4)
    return out


# ---------------------------------------------------------------- conformer layer pieces
@triton.jit
def _bias_rms(x_ptr, b_ptr, h_ptr, N, eps, HAS_B: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=m, other=0.0)
    if HAS_B:
        x = (x.to(tl.float32) + tl.load(b_ptr + offs, mask=m, other=0.0).to(tl.float32)).to(tl.float16)
        tl.store(x_ptr + row * N + offs, x, mask=m)
    xf = x.to(tl.float32)
    var = tl.sum(xf * xf, 0) / N
    tl.store(h_ptr + row * N + offs, (xf * tl.rsqrt(var + eps)).to(tl.float16), mask=m)


def bias_rms(x, b, h, eps):
    """x += b (if given); h = rms(x). x, h [R, N] fp16."""
    R, N = x.shape
    _bias_rms[(R,)](x, b if b is not None else x, h, N, eps, HAS_B=b is not None,
                    BLOCK=triton.next_power_of_2(N), num_warps=4)


@triton.jit
def _glu(p_ptr, g_ptr, C, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < C
    a = tl.load(p_ptr + r * 2 * C + c, mask=m, other=0.0).to(tl.float32)
    g = tl.load(p_ptr + r * 2 * C + C + c, mask=m, other=0.0).to(tl.float32)
    s = (1.0 / (1.0 + tl.exp(-g))).to(tl.float16).to(tl.float32)
    tl.store(g_ptr + r * C + c, (a * s).to(tl.float16), mask=m)


def glu(p, out):
    R, C2 = p.shape
    C = C2 // 2
    _glu[(R, triton.cdiv(C, 1024))](p, out, C, BLOCK=1024, num_warps=4)


@triton.jit
def _dw_silu(g_ptr, w_ptr, b_ptr, pos_ptr, len_ptr, out_ptr, C, K: tl.constexpr, BLOCK: tl.constexpr):
    """out[r] = SiLU(b + sum_j w[j] * g[r + j - K//2]) over frames of the same clip (zero padding)."""
    r = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < C
    t = tl.load(pos_ptr + r)
    L = tl.load(len_ptr + r)
    acc = tl.load(b_ptr + c, mask=m, other=0.0).to(tl.float32)
    for j in tl.static_range(K):
        tt = t + j - K // 2
        ok = (tt >= 0) & (tt < L)
        v = tl.load(g_ptr + (r + j - K // 2).to(tl.int64) * C + c, mask=m & ok, other=0.0).to(tl.float32)
        acc += v * tl.load(w_ptr + j * C + c, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + r.to(tl.int64) * C + c, _silu(acc).to(tl.float16), mask=m)


def dw_silu(g, w, b, pos, ln, out):
    R, C = g.shape
    _dw_silu[(R, triton.cdiv(C, 256))](g, w, b, pos, ln, out, C, K=w.shape[0], BLOCK=256, num_warps=2)


@triton.jit
def _qkv_rope(qkv_ptr, qn_ptr, kn_ptr, cos_ptr, sin_ptr, pos_ptr, base_ptr, hs_ptr, q_ptr, k_ptr, v_ptr, eps,
              H: tl.constexpr, D: tl.constexpr, DP: tl.constexpr):
    """Per row r and head: RMS-norm q/k heads, rotate by the frame position, scatter q/k/v to [B, H, T, D]."""
    r = tl.program_id(0)
    ph = tl.program_id(1)
    part = ph // H
    h = ph % H
    d = tl.arange(0, DP)
    dm = d < D
    src = qkv_ptr + r.to(tl.int64) * 3 * H * D + part * H * D + h * D
    x = tl.load(src + d, mask=dm, other=0.0).to(tl.float32)
    dst = tl.load(base_ptr + r) + h * tl.load(hs_ptr + r)
    if part < 2:
        var = tl.sum(x * x, 0) / D
        inv = tl.rsqrt(var + eps)
        pd = tl.where(d < D // 2, d + D // 2, d - D // 2)
        xp = tl.load(src + pd, mask=dm, other=0.0).to(tl.float32)
        if part == 0:
            w = tl.load(qn_ptr + d, mask=dm, other=0.0).to(tl.float32)
            wp = tl.load(qn_ptr + pd, mask=dm, other=0.0).to(tl.float32)
        else:
            w = tl.load(kn_ptr + d, mask=dm, other=0.0).to(tl.float32)
            wp = tl.load(kn_ptr + pd, mask=dm, other=0.0).to(tl.float32)
        xn = ((x * inv).to(tl.float16).to(tl.float32) * w).to(tl.float16).to(tl.float32)
        xpn = ((xp * inv).to(tl.float16).to(tl.float32) * wp).to(tl.float16).to(tl.float32)
        t = tl.load(pos_ptr + r)
        c = tl.load(cos_ptr + t * D + d, mask=dm, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + t * D + d, mask=dm, other=0.0).to(tl.float32)
        sign = tl.where(d < D // 2, -1.0, 1.0)
        out = xn * c + sign * xpn * s
        if part == 0:
            tl.store(q_ptr + dst + d, out.to(tl.float16), mask=dm)
        else:
            tl.store(k_ptr + dst + d, out.to(tl.float16), mask=dm)
    else:
        tl.store(v_ptr + dst + d, x.to(tl.float16), mask=dm)


def qkv_rope(qkv, qn, kn, cos, sin, pos, base, hs, q, k, v, eps, H, D):
    R = qkv.shape[0]
    _qkv_rope[(R, 3 * H)](qkv, qn, kn, cos, sin, pos, base, hs, q, k, v, eps, H=H, D=D,
                          DP=triton.next_power_of_2(D), num_warps=1)


@triton.jit
def _gather_heads(o_ptr, bi_ptr, t_ptr, s_b, s_h, s_t, out_ptr, H: tl.constexpr, D: tl.constexpr, DP: tl.constexpr):
    r = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, DP)
    dm = d < D
    src = tl.load(bi_ptr + r).to(tl.int64) * s_b + h * s_h + tl.load(t_ptr + r).to(tl.int64) * s_t
    tl.store(out_ptr + r.to(tl.int64) * H * D + h * D + d, tl.load(o_ptr + src + d, mask=dm), mask=dm)


def gather_heads(o, bi, t, out, H, D):
    """out[r, h*D:(h+1)*D] = o[bi[r], h, t[r], :] for o [B, H, T, D] with unit stride on D."""
    assert o.stride(3) == 1
    R = out.shape[0]
    _gather_heads[(R, H)](o, bi, t, o.stride(0), o.stride(1), o.stride(2), out, H=H, D=D,
                          DP=triton.next_power_of_2(D), num_warps=1)
