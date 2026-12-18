"""Small-batch decoder projections read directly from the release's 4-bit weights.

Each decoding step multiplies a few rows by every decoder matrix and the tied output
table. In FP32 that streams about 300 MB of unpacked weights per step. This kernel
reads the packed bytes instead and reconstructs each weight exactly in registers.
Larger inputs, such as the decoder prompt and encoder states, keep the dense path.
"""

import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

from . import runtime

ROWS = 8


@lru_cache(maxsize=1)
def kernel():
    """Return the compiled kernel, or None when this CPU or toolchain cannot run it."""
    try:
        flags = Path("/proc/cpuinfo").read_text().split()
    except OSError:
        return None
    if "avx512f" not in flags:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "q4.so"
        try:
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-mavx512f",
                    "-ffp-contract=off",
                    "-fPIC",
                    "-shared",
                    str(Path(__file__).with_name("q4.cpp")),
                    "-o",
                    str(lib),
                ],
                check=True,
                capture_output=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        lib = ct.CDLL(str(lib))
    lib.q4_gemm.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 4
    lib.q4_hadamard.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 2
    lib.q4_gemm.restype = lib.q4_hadamard.restype = ct.c_int
    return lib


def pack(qweight, n, k):
    """Reorder release nibbles so each 64-byte group expands without shuffles."""
    q = runtime._unpack_nbit(qweight, 4, n * k).to(torch.uint8).reshape(n, k // 128, 2, 64)
    return (q[:, :, 0] | (q[:, :, 1] << 4)).contiguous()


class Q4Linear(torch.nn.Module):
    def __init__(self, qweight, scales, dense, bias, hadamard, wide=None):
        super().__init__()
        self.out_features, self.in_features = dense.shape
        self.packed = pack(qweight, self.out_features, self.in_features)
        self.scales = scales.float().contiguous()
        # More than ROWS rows: `wide` if given (exact weights on AMX), else `dense`.
        self.wide = wide
        self.dense = None if wide is not None else dense
        self.bias = bias
        self.hadamard = hadamard
        self.lib = kernel()

    def forward(self, x):
        shape = x.shape[:-1]
        rows = x.reshape(-1, self.in_features)
        if rows.shape[0] > ROWS or x.dtype != torch.float32:
            if self.wide is not None:
                return self.wide(x)
            return F.linear(x, self.dense, self.bias)
        rows = rows.contiguous()
        m = rows.shape[0]
        if self.hadamard > 1:
            rotated = torch.empty_like(rows)
            self.lib.q4_hadamard(m, self.in_features, rows.data_ptr(), rotated.data_ptr())
            rows = rotated
        y = rows.new_empty(m, self.out_features)
        self.lib.q4_gemm(
            m,
            self.out_features,
            self.in_features,
            rows.data_ptr(),
            self.packed.data_ptr(),
            self.scales.data_ptr(),
            y.data_ptr(),
        )
        if self.bias is not None:
            y += self.bias
        return y.reshape(*shape, self.out_features)


def usable(layer):
    return (
        kernel() is not None
        and layer.bits == 4
        and layer.group_size == 128
        and layer.sym
        and layer.in_features % 128 == 0
        and getattr(layer, "inv_scale", None) is None
        and layer.hadamard_block in (0, 1, 128)
    )


def head(lm, wide=None):
    """Tied output table: same packing, no rotation."""
    shared = lm.shared
    if kernel() is None or shared.bits != 4 or shared.group_size != 128:
        return lm
    dense = shared.dequantize(torch.float32)
    return Q4Linear(
        shared.qweight,
        shared.scales,
        dense,
        lm.bias,
        0,
        wide(dense, lm.bias, 0, shared.scales) if wide else None,
    ).eval()
