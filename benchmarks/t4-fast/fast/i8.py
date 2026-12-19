"""ctypes wrappers: CUTLASS INT8 GEMMs (cu/i8gemm.so) and fused per-row INT8 activation quantizers (cu/qk.so)."""
import ctypes as ct
import os
import subprocess

import torch

CU = os.environ.get("SKIM_CU", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cu"))
CUDA = os.environ.get("SKIM_CUDA", "/tmp/cuda")  # nvcc 12.8 + CUTLASS 3.9.2 (setup_cuda.sh)
CC = torch.cuda.get_device_capability()
if os.environ.get("SKIM_SM"):  # e.g. SKIM_SM=75: build the T4 kernels (PTX-JITed on newer GPUs), T4 tile choices
    CC = divmod(int(os.environ["SKIM_SM"]), 10)
SM = f"sm_{CC[0]}{CC[1]}"  # build for the GPU in use: sm_75 (T4), sm_86 (A10G), sm_89 (L4), sm_80 (A100)
SM80 = CC >= (8, 0)  # multistage cp.async + mma.m16n8k32 GEMMs (cu/i8gemm.cu, -DSKIM_SM80)
NVCC = [f"{CUDA}/bin/nvcc", "-O3", "-std=c++17", f"-arch={SM}", "--shared", "-Xcompiler", "-fPIC",
        "--expt-relaxed-constexpr", f"-I{CUDA}/cutlass/include", f"-I{CUDA}/include", f"-L{CUDA}/lib",
        "-cudart", "shared"]


def _build(name):
    src, so = f"{CU}/{name}.cu", f"{CU}/{name}.{SM}.so"
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run(NVCC + (["-DSKIM_SM80"] if SM80 else []) + ["-o", so, src], check=True)
    return ct.CDLL(so)


_g = _build("i8gemm")
_q = _build("qk")
VP, I, LL = ct.c_void_p, ct.c_int, ct.c_longlong
_g.i8_gemm.argtypes = [I] * 5 + [VP] * 7 + [ct.c_size_t, VP]
_q.rms_q.argtypes = [I, VP, VP, VP, VP, I, ct.c_float, VP]
_q.swiglu_q.argtypes = [I, VP, VP, VP, I, VP]
_q.heads_q.argtypes = [I, VP, VP, VP, LL, LL, LL, VP, VP, I, VP]
_q.glu_dw_q.argtypes = [I, I, VP, VP, VP, VP, VP, VP, VP, I, VP, VP]
_q.quant.argtypes = [I, VP, LL, VP, I, I, VP, VP, I, VP]
_q.qkv_rope.argtypes = [VP] * 11 + [ct.c_float, I, VP]
_ws = None
CFG = {}  # (N, K) -> tile config for large-M (encoder) GEMMs; see cu/i8gemm.cu for the numbers. Default 0.
if SM80:  # measured on an L4 with ebench.py (117.9 ms of encoder GEMMs per pass vs 126.0 ms all-c0)
    CFG.update({(1536, 768): 11, (4608, 768): 11})
if os.environ.get("SKIM_ENC_CFG"):  # "N:K:cfg,N:K:cfg" or a single cfg for every shape (tuning, ebench.py)
    v = os.environ["SKIM_ENC_CFG"]
    if ":" in v:
        for e in v.split(","):
            n, k, c = map(int, e.split(":"))
            CFG[(n, k)] = c
    else:
        DEFAULT = int(v)
DEFAULT = globals().get("DEFAULT", 0)


def _st():
    return torch.cuda.current_stream().cuda_stream


def _chk(r, what):
    if r:
        raise RuntimeError(f"{what} failed with {r}")


def gemm(a, sa, w, sw, bias, out, residual=False, cfg=None):
    """out (= or +=) sa[m] * (a @ w.T)[m, n] * sw[n] + bias[n]. a [M, K] int8, w [N, K] int8, out [M, N] fp16."""
    global _ws
    M, K = a.shape
    N = w.shape[0]
    if M == 0:
        return out
    if _ws is None:
        _ws = torch.empty(16 << 20, dtype=torch.uint8, device="cuda")
    if cfg is None:
        cfg = CFG.get((N, K), DEFAULT)
    _chk(_g.i8_gemm(cfg, int(residual), M, N, K, a.data_ptr(), w.data_ptr(), sa.data_ptr(), sw.data_ptr(),
                    bias.data_ptr(), out.data_ptr(), _ws.data_ptr(), _ws.numel(), _st()), "i8_gemm")
    return out


def rms_q(x, q, s, eps, hout=None):
    _chk(_q.rms_q(x.shape[1], x.data_ptr(), q.data_ptr(), s.data_ptr(), 0 if hout is None else hout.data_ptr(),
                  x.shape[0], eps, _st()), "rms_q")


def swiglu_q(gu, q, s):
    _chk(_q.swiglu_q(gu.shape[1] // 2, gu.data_ptr(), q.data_ptr(), s.data_ptr(), gu.shape[0], _st()), "swiglu_q")


def heads_q(o, bi, ti, q, s):
    """o [B, H, T, D] (any strides, unit on D); rows: o[bi[r], :, ti[r], :] concatenated over heads."""
    assert o.stride(3) == 1
    _chk(_q.heads_q(o.shape[1] * o.shape[3], o.data_ptr(), bi.data_ptr(), ti.data_ptr(), o.stride(0), o.stride(1),
                    o.stride(2), q.data_ptr(), s.data_ptr(), q.shape[0], _st()), "heads_q")


_gbuf = None


def glu_dw_q(p, w, b, pos, ln, q, s):
    global _gbuf
    n = p.shape[0] * (p.shape[1] // 2)
    if _gbuf is None or _gbuf.numel() < n:
        _gbuf = torch.empty(n, dtype=torch.float16, device=p.device)
    _chk(_q.glu_dw_q(p.shape[1] // 2, w.shape[0], p.data_ptr(), w.data_ptr(), b.data_ptr(), pos.data_ptr(),
                     ln.data_ptr(), q.data_ptr(), s.data_ptr(), p.shape[0], _gbuf.data_ptr(), _st()), "glu_dw_q")


def qkv_rope(qkv, qn, kn, cos, sin, pos, base, hs, q, k, v, eps):
    """Encoder q/k head RMS-norm + RoPE and v copy, scattered to the per-bucket flat buffers (H=8, D=96)."""
    _chk(_q.qkv_rope(qkv.data_ptr(), qn.data_ptr(), kn.data_ptr(), cos.data_ptr(), sin.data_ptr(), pos.data_ptr(),
                     base.data_ptr(), hs.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(), eps, qkv.shape[0],
                     _st()), "qkv_rope")


def quant(x, q, s, idx=None, silu=False, rot=False):
    """q[r] = int8(rot(silu(x[idx[r]]))) with per-row scale s[r]."""
    M = q.shape[0]
    _chk(_q.quant(x.shape[1], x.data_ptr(), x.stride(0), 0 if idx is None else idx.data_ptr(), int(silu), int(rot),
                  q.data_ptr(), s.data_ptr(), M, _st()), "quant")


def hadamard(n, device="cuda"):
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / n ** 0.5).to(device)


def rot_in(w, blk=128):
    """w [N, K] -> w @ blockdiag(H_blk) (rotation of the input dimension)."""
    H = hadamard(blk, w.device).to(w.dtype)
    return (w.reshape(w.shape[0], -1, blk) @ H).reshape(w.shape)


def rot_out(w, blk=128):
    """w [N, ...] -> blockdiag(H_blk) @ w (rotation of the output dimension); also for bias vectors."""
    H = hadamard(blk, w.device).to(w.dtype)
    w2 = w.reshape(-1, blk, w.numel() // w.shape[0])
    return torch.einsum("ij,bjk->bik", H, w2).reshape(w.shape)


def qweight(w):
    """Per-output-channel symmetric int8: (q [N, K] int8 cuda, scale [N] fp32 cuda)."""
    w = w.float()
    sc = w.abs().amax(1).clamp(min=1e-12) / 127
    q = torch.round(w / sc[:, None]).clamp(-127, 127).to(torch.int8)
    return q.cuda().contiguous(), sc.cuda().contiguous()
