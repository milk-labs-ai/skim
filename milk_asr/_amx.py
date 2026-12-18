"""Encoder matrix products with AMX BF16 tiles at FP32-level accuracy.

The release's 4-bit weights, (q - 8) * scale with FP16 scales, split exactly into
two BF16 parts. FP32 activations split into three BF16 limbs. AMX multiplies BF16
pairs exactly and accumulates in FP32. Keeping the five largest of the six limb and
part products leaves an omitted term below FP32 rounding, so results differ from an
FP32 matrix product only by rounding order.
"""

import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import torch

from . import _q4

PAIRS = {2: ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0)), 1: ((0, 0), (1, 0), (2, 0))}
KC, MC = 768, 192


@lru_cache(maxsize=1)
def kernel():
    """Return the compiled kernel, or None when this CPU or toolchain cannot run it."""
    try:
        flags = set(Path("/proc/cpuinfo").read_text().split())
    except OSError:
        return None
    if not {"amx_tile", "amx_bf16", "avx512_bf16", "avx512bw"} <= flags:
        return None
    if _q4.kernel() is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "amx.so"
        try:
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-mavx512f",
                    "-mavx512bw",
                    "-mavx512bf16",
                    "-mamx-tile",
                    "-mamx-bf16",
                    "-ffp-contract=off",
                    "-fPIC",
                    "-shared",
                    str(Path(__file__).with_name("amx.cpp")),
                    "-o",
                    str(lib),
                ],
                check=True,
                capture_output=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        lib = ct.CDLL(str(lib))
    lib.amx_init.restype = ct.c_int
    lib.amx_split.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 2
    lib.amx_gemm.argtypes = (
        [ct.c_int] * 3 + [ct.c_void_p] * 2 + [ct.c_int] + [ct.c_void_p] * 2 + [ct.c_int] * 2
    )
    lib.amx_gemm.restype = ct.c_int
    if not lib.amx_init():
        return None
    return lib


def enable():
    """Request tile state in this process. Call in each worker after fork."""
    lib = kernel()
    return lib is not None and bool(lib.amx_init())


def split(weight):
    """Return exact BF16 parts of an FP32 weight, or None if two parts cannot hold it."""
    hi = weight.bfloat16()
    if torch.equal(hi.float(), weight):
        return [hi]
    lo = (weight - hi.float()).bfloat16()
    if torch.equal(hi.float() + lo.float(), weight):
        return [hi, lo]
    return None


class AmxLinear(torch.nn.Module):
    """y = x W^T + b, optionally rotating 128-wide blocks of x first."""

    def __init__(self, weight, bias, hadamard=0):
        super().__init__()
        n, k = weight.shape
        if k % 128 if hadamard > 1 else k % 32:
            raise ValueError("Unsupported input width")
        parts = split(weight.float())
        if parts is None:
            raise ValueError("Weight is not exactly representable")
        self.in_features, self.out_features = k, n
        self.padded = -(-n // 32) * 32
        blocks = []
        for part in parts:
            if self.padded != n:
                part = torch.nn.functional.pad(part, (0, 0, 0, self.padded - n))
            # [N/16][K/2][16][2]: each 32 x 16 B tile is one contiguous kilobyte.
            blocks.append(
                part.view(self.padded // 16, 16, k // 2, 2).permute(0, 2, 1, 3).contiguous()
            )
        self.packed = torch.stack(blocks).view(torch.int16)
        self.pairs = torch.tensor(PAIRS[len(parts)], dtype=torch.uint8).flatten()
        self.bias = bias.float() if bias is not None else None
        self.hadamard = hadamard
        self.lib = kernel()
        self.q4 = _q4.kernel()

    def forward(self, x):
        shape = x.shape[:-1]
        k = self.in_features
        rows = x.reshape(-1, k).contiguous()
        m = rows.shape[0]
        if self.hadamard > 1:
            rotated = torch.empty_like(rows)
            self.q4.q4_hadamard(m, k, rows.data_ptr(), rotated.data_ptr())
            rows = rotated
        mp = -(-m // 16) * 16
        limbs = torch.empty(3 * mp * k, dtype=torch.int16)
        self.lib.amx_split(m, mp, k, 3, rows.data_ptr(), limbs.data_ptr())
        out = torch.empty(mp, self.padded)
        ok = self.lib.amx_gemm(
            mp,
            self.padded,
            k,
            limbs.data_ptr(),
            self.packed.data_ptr(),
            len(self.pairs) // 2,
            self.pairs.data_ptr(),
            out.data_ptr(),
            KC,
            MC,
        )
        if not ok:
            raise RuntimeError("AMX kernel rejected its inputs")
        y = out[:m, : self.out_features]
        if self.bias is not None:
            y = y + self.bias
        elif self.padded != self.out_features or mp != m:
            y = y.contiguous()
        return y.reshape(*shape, self.out_features)


class AmxConv1d(torch.nn.Module):
    """Conv1d over (batch, channels, time) as one product over time windows."""

    def __init__(self, conv):
        super().__init__()
        if conv.groups != 1 or conv.stride != (1,) or conv.padding_mode != "zeros":
            raise ValueError("Unsupported convolution")
        self.kernel = conv.kernel_size[0]
        self.dilation = conv.dilation[0]
        self.padding = conv.padding[0]
        if 2 * self.padding != self.dilation * (self.kernel - 1):
            raise ValueError("Expected length-preserving padding")
        self.channels = conv.in_channels
        self.linear = AmxLinear(conv.weight.reshape(conv.out_channels, -1), conv.bias)
        self.weight = conv.weight  # Read by callers for dtype only.

    def forward(self, x):
        b, c, t = x.shape
        if self.kernel == 1:
            rows = x.transpose(1, 2)
        else:
            p = torch.nn.functional.pad(x, (self.padding, self.padding))
            sb, sc, st = p.stride()
            # rows[b, t, c, j] = x[b, c, t + j * dilation - padding]
            rows = p.as_strided((b, t, c, self.kernel), (sb, st, sc, self.dilation * st))
            rows = rows.reshape(b, t, c * self.kernel)
        return self.linear(rows).transpose(1, 2).contiguous()


class AmxTimeHead(torch.nn.Module):
    """A pointwise Conv1d applied to (batch, time, channels) states, as in the CTC head."""

    def __init__(self, conv):
        super().__init__()
        self.linear = AmxLinear(conv.weight.reshape(conv.out_channels, -1), conv.bias)
        self.weight = conv.weight  # Read by callers for dtype only.

    def forward(self, hidden_states):
        return self.linear(hidden_states)
