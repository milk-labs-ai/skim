"""Triton helpers for the channels-last word-boundary head and the audio upload (sm_75, no tensor-core dots)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _row_stat(x_ptr, out_ptr, mean_ptr, R, C: tl.constexpr, BR: tl.constexpr, CENTER: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    rm = r < R
    c = tl.arange(0, C)
    v = tl.load(x_ptr + r[:, None].to(tl.int64) * C + c[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
    if CENTER:
        m = tl.load(mean_ptr + r, mask=rm, other=0.0)
        v = v - m[:, None]
        v = v * v
    tl.store(out_ptr + r, tl.sum(v, 1), mask=rm)


def row_stat(x, out, mean=None):
    """out[r] = sum_c x[r, c] (mean is None) or sum_c (x[r, c] - mean[r])^2, in fp32. x [R, C] fp16."""
    R, C = x.shape
    BR = 16
    _row_stat[(triton.cdiv(R, BR),)](x, out, mean if mean is not None else out, R, C=C, BR=BR,
                                     CENTER=mean is not None, num_warps=4)


@triton.jit
def _norm_apply(x_ptr, mean_ptr, std_ptr, ok_ptr, w_ptr, b_ptr, out_ptr, R, C: tl.constexpr, BR: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    rm = r < R
    c = tl.arange(0, C)
    off = r[:, None].to(tl.int64) * C + c[None, :]
    v = tl.load(x_ptr + off, mask=rm[:, None], other=0.0).to(tl.float32)
    m = tl.load(mean_ptr + r, mask=rm, other=0.0)
    s = tl.load(std_ptr + r, mask=rm, other=1.0)
    ok = tl.load(ok_ptr + r, mask=rm, other=0)
    w = tl.load(w_ptr + c).to(tl.float32)
    b = tl.load(b_ptr + c).to(tl.float32)
    y = (v - m[:, None]) / s[:, None] * w[None, :] + b[None, :]
    y = tl.where(ok[:, None] != 0, y, 0.0)
    tl.store(out_ptr + off, y.to(tl.float16), mask=rm[:, None])


def norm_apply(x, mean, std, ok, w, b, out):
    """out = ((x - mean[r]) / std[r]) * w + b where ok[r], else 0 (fp16). Masked GroupNorm(1 group) apply."""
    R, C = x.shape
    BR = 16
    _norm_apply[(triton.cdiv(R, BR),)](x, mean, std, ok, w, b, out, R, C=C, BR=BR, num_warps=4)


@triton.jit
def _pad_rows(src_ptr, starts_ptr, lens_ptr, out_ptr, L, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    n = tl.load(lens_ptr + b)
    s0 = tl.load(starts_ptr + b)
    m = i < L
    v = tl.load(src_ptr + s0 + i, mask=m & (i < n), other=0.0)
    tl.store(out_ptr + b.to(tl.int64) * L + i, v, mask=m)


def pad_rows(flat, starts, lens, L):
    """[B, L] fp32 rows flat[starts[b] : starts[b] + lens[b]], zero padded. starts int64, lens int32 (cuda)."""
    B = lens.numel()
    out = torch.empty(B, L, device=flat.device, dtype=flat.dtype)
    _pad_rows[(B, triton.cdiv(L, 4096))](flat, starts, lens, out, L, BLOCK=4096, num_warps=4)
    return out
