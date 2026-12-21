"""Encoder matrix products with AMX tiles at FP32-level accuracy.

The release's 4-bit weights are (q - 8) * scale with FP16 scales per 128 inputs. Their
products run on 8-bit tiles: each 128-value group of an activation row becomes 24-bit
fixed point, in three signed 8-bit digits under one FP32 unit. Tiles sum the digits
times the integers q - 8 exactly, and the kernel combines and scales the group sums in
FP32 (amx8.cpp). The result is closer to the exact product than an FP32 matrix product.

Other weights, such as the BF16 alignment heads, run on BF16 tiles (amx.cpp). FP32
activations split into three BF16 limbs, which AMX multiplies exactly and accumulates in
FP32. A weight has one BF16 part if exact, else two, keeping the five largest of the six
limb and part products. The omitted term is below FP32 rounding.

`reduce_precision` is an opt-in trade of that accuracy for speed: products with 4-bit or
single-part BF16 weights drop the last digit or limb of the activations.
"""

import ctypes as ct
import inspect
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import torch

from . import _q4, runtime

# Grouped by weight part so each part's tiles load once per K step.
PAIRS = {2: ((0, 0), (1, 0), (2, 0), (1, 1), (0, 1)), 1: ((0, 0), (1, 0), (2, 0))}
KC, MC = 768, 192
# Columns per weight chunk. A chunk stays in L2 while every row block passes over it, so
# BF16 weights of more than WIDE inputs, at two bytes each, take half the columns. NC8 is
# for 4-bit weights and splits the model's 768 outputs evenly.
NC, NC8 = 512, 384
WIDE = 1024
GROUP = 128


@lru_cache(maxsize=1)
def kernel():
    """Return the compiled kernel, or None when this CPU or toolchain cannot run it."""
    try:
        flags = set(Path("/proc/cpuinfo").read_text().split())
    except OSError:
        return None
    if not {"amx_tile", "amx_bf16", "amx_int8", "avx512_bf16", "avx512bw", "gfni"} <= flags:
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
                    "-mamx-int8",
                    "-mgfni",
                    "-ffp-contract=off",
                    "-fPIC",
                    "-shared",
                    str(Path(__file__).with_name("amx.cpp")),
                    str(Path(__file__).with_name("amx8.cpp")),
                    str(Path(__file__).with_name("sub.cpp")),
                    str(Path(__file__).with_name("block.cpp")),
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
    lib.amx_prep.argtypes = [ct.c_int] * 3 + [ct.c_long] + [ct.c_int] * 2 + [ct.c_void_p] * 2
    lib.amx_prep.restype = ct.c_int
    lib.amx8_prep.argtypes = (
        [ct.c_int] * 3 + [ct.c_long] + [ct.c_int] * 2 + [ct.c_void_p] * 2 + [ct.c_float, ct.c_void_p]
    )
    lib.amx8_prep.restype = ct.c_int
    lib.amx8_gemm.argtypes = (
        [ct.c_int] * 4 + [ct.c_void_p] * 5
        + [ct.c_long, ct.c_float, ct.c_void_p, ct.c_long] + [ct.c_int] * 2
    )
    lib.amx8_gemm.restype = ct.c_int
    lib.amx8_swiglu.argtypes = (
        [ct.c_int] * 4 + [ct.c_void_p] * 4 + [ct.c_int, ct.c_void_p] + [ct.c_int] * 2
    )
    lib.amx8_swiglu.restype = ct.c_int
    lib.amx_gemm.argtypes = (
        [ct.c_int] * 3 + [ct.c_void_p] * 2 + [ct.c_int] + [ct.c_void_p] * 3 + [ct.c_int] * 2
    )
    lib.amx_gemm.restype = ct.c_int
    lib.amx_gemm_q.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 5 + [ct.c_int] * 2
    lib.amx_gemm_q.restype = ct.c_int
    lib.sub_front.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 8
    lib.sub_depthwise.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 5
    lib.sub_mask_silu.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 2
    lib.sub_front.restype = lib.sub_depthwise.restype = lib.sub_mask_silu.restype = ct.c_int
    lib.block_conv.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 8
    lib.block_conv.restype = ct.c_int
    lib.amx8_rows.argtypes = [ct.c_int] * 3 + [ct.c_void_p, ct.c_long, ct.c_int] + [ct.c_void_p] * 4
    lib.amx8_rows.restype = ct.c_int
    lib.amx_prep_taps.argtypes = [ct.c_int] * 4 + [ct.c_long] + [ct.c_int] * 3 + [ct.c_void_p] * 2
    lib.amx_prep_taps.restype = ct.c_int
    lib.head_norm.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 4 + [ct.c_float, ct.c_int, ct.c_void_p]
    lib.head_norm.restype = ct.c_int
    if not lib.amx_init():
        return None
    return lib


def enable():
    """Request tile state in this process. Call in each worker after fork."""
    lib = kernel()
    return lib is not None and bool(lib.amx_init())


_scratch = [torch.empty(0, dtype=torch.int16), torch.empty(0, dtype=torch.int16)]


def scratch(n, slot=0):
    """Reusable buffer for a product's split activations, in int16 units. Each worker
    process runs one product at a time; a fused feed-forward keeps its second product's
    activations in slot 1."""
    if _scratch[slot].numel() < n:
        _scratch[slot] = torch.empty(n, dtype=torch.int16)
    return _scratch[slot]


class Sum(NamedTuple):
    """Where a product adds its rows y: out = onto + gain * y. Both are contiguous FP32
    tensors of one shape and may be the same one."""

    onto: torch.Tensor
    gain: float
    out: torch.Tensor


def factor(weight, scales):
    """Return q, exact in BF16, with weight == q * scale per 128 inputs, or None.

    For the 4-bit layers q holds the integers q - 8. A BF16 weight factors with
    unit scales.
    """
    n, k = weight.shape
    if k % GROUP:
        return None
    if scales is None:
        scales = torch.ones(n, k // GROUP)
    if tuple(scales.shape) != (n, k // GROUP):
        return None
    s = scales.float().repeat_interleave(GROUP, dim=1)
    q = torch.where(s != 0, weight / torch.where(s != 0, s, 1), 0)
    if not torch.equal(q.bfloat16().float(), q) or not torch.equal(q * s, weight):
        return None
    return q, scales.float()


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
    """y = x W^T + b, optionally rotating 128-wide blocks of x first.

    With `scales` (out x in / 128) of a 4-bit layer, the weight is stored as its 8-bit
    integers and the product runs on 8-bit tiles. A weight that is exact in BF16 is
    stored as is, with unit scales. Otherwise it is stored as BF16 parts.
    """

    def __init__(self, weight, bias, hadamard=0, scales=None, nc=NC8):
        super().__init__()
        n, k = weight.shape
        if k % 128 if hadamard > 1 else k % 32:
            raise ValueError("Unsupported input width")
        weight = weight.float()
        self.in_features, self.out_features = k, n
        # Activation parts per product, 8-bit digits or BF16 limbs: 3, or 2 after
        # reduce_precision.
        self.limbs = 3
        self.padded = -(-n // 32) * 32
        pad = self.padded - n
        self.bias = None
        if bias is not None:
            self.bias = torch.nn.functional.pad(bias.float(), (0, pad))
        self.hadamard = hadamard
        self.lib = kernel()
        # An RMS norm folded into the split of the activations.
        self.norm_weight, self.eps = None, 0.0
        self.scales, self.eight = None, False
        factored = factor(weight, scales)
        if factored is not None:
            q, scales = factored
            q = torch.nn.functional.pad(q, (0, 0, 0, pad))
            # [K/128][N]: one group's scales for 32 columns are contiguous.
            self.scales = torch.nn.functional.pad(scales.float(), (0, 0, 0, pad)).t().contiguous()
            self.eight = bool((q == q.round()).all()) and q.abs().max().item() <= 8
            if self.eight:
                # Chunks of nc columns in the read order of amx8.cpp.
                self.nc = nc
                self.packed = torch.cat([
                    c.view(-1, 2, 16, k // 128, 2, 4, 16).permute(3, 0, 4, 1, 6, 2, 5).flatten()
                    for c in q.to(torch.int8).split(self.nc)
                ])
                return
            # Chunks of nc columns, each [K/128][N/16][K step][16][2] in read order.
            self.nc = NC // 2 if k > WIDE else NC
            self.packed = torch.cat([
                c.reshape(-1, 16, k // 128, 4, 16, 2).permute(2, 0, 3, 4, 1, 5).flatten()
                for c in q.bfloat16().split(self.nc)
            ]).view(torch.int16)
            return
        parts = split(weight)
        if parts is None:
            raise ValueError("Weight is not exactly representable")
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

    def absorb_norm(self, norm):
        """Apply an RMS norm module to each input row before the product."""
        if not self.eight:
            raise ValueError("Only 8-bit products take a norm")
        self.norm_weight = norm.weight.detach().float().contiguous()
        self.eps = float(norm.variance_epsilon)

    def forward(self, x, to=None):
        return self.product(*self.split(x), to)

    @property
    def sums(self):
        """Whether product takes a Sum."""
        return self.eight and self.padded == self.out_features

    def room(self, mp, slot=0):
        """Scratch for the split activations of mp rows."""
        n = self.limbs * mp * self.in_features
        if self.eight:
            # One byte per digit, then one FP32 unit per row and group.
            n = n // 2 + 2 * mp * (self.in_features // GROUP)
        return scratch(n, slot)

    def split(self, x):
        """Limbs or digits of the input rows: (them, rows, padded rows, leading shape)."""
        shape = x.shape[:-1]
        k = self.in_features
        rows = x.reshape(-1, k)
        if rows.stride(1) != 1 or x.dtype != torch.float32:
            rows = rows.float().contiguous()
        m = rows.shape[0]
        mp = -(-m // 16) * 16
        limbs = self.room(mp)
        if self.eight:
            ok = self.lib.amx8_prep(
                m, mp, k, rows.stride(0), int(self.hadamard > 1), self.limbs, rows.data_ptr(),
                self.norm_weight.data_ptr() if self.norm_weight is not None else None,
                self.eps, limbs.data_ptr(),
            )
        else:
            ok = self.lib.amx_prep(
                m, mp, k, rows.stride(0), int(self.hadamard > 1), self.limbs,
                rows.data_ptr(), limbs.data_ptr(),
            )
        if not ok:
            raise RuntimeError("AMX kernel rejected its inputs")
        return limbs, m, mp, shape

    def product(self, limbs, m, mp, shape, to=None):
        """y from the split activations of its input rows, or the Sum `to` with it."""
        k, n = self.in_features, self.padded
        bias = self.bias.data_ptr() if self.bias is not None else None
        if to is not None:
            if not self.sums or to.out.shape != (*shape, n) or to.onto.shape != to.out.shape:
                raise ValueError("Unsupported sum")
            out = to.out
        else:
            out = torch.empty(m if self.eight else mp, n)
        if self.eight:
            ok = self.lib.amx8_gemm(
                m, mp, n, k, limbs.data_ptr(), self.packed.data_ptr(), self.scales.data_ptr(),
                bias, to.onto.data_ptr() if to else None, n, to.gain if to else 1.0,
                out.data_ptr(), n, self.nc, self.limbs,
            )
        elif self.scales is not None:
            ok = self.lib.amx_gemm_q(
                mp, n, k, limbs.data_ptr(), self.packed.data_ptr(), self.scales.data_ptr(),
                bias, out.data_ptr(), self.nc, self.limbs,
            )
        else:
            if self.limbs != 3:
                raise RuntimeError("BF16 weight parts need three activation limbs")
            ok = self.lib.amx_gemm(
                mp, n, k, limbs.data_ptr(), self.packed.data_ptr(),
                len(self.pairs) // 2, self.pairs.data_ptr(), bias, out.data_ptr(),
                KC, MC,
            )
        if not ok:
            raise RuntimeError("AMX kernel rejected its inputs")
        if to is not None:
            return out
        y = out[:m, : self.out_features]
        if self.padded != self.out_features:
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


class TapConv(torch.nn.Module):
    """A length-preserving Conv1d over channels-last frames, its taps read in place.

    Input: (batch, frames + 2 * padding, channels) with the zero padding in place.
    Output: (batch, frames, out channels). The weight is reordered to (tap, channel)
    inputs, exactly.
    """

    def __init__(self, conv):
        super().__init__()
        k, d, p = conv.kernel_size[0], conv.dilation[0], conv.padding[0]
        if (
            conv.groups != 1 or conv.stride != (1,) or conv.padding_mode != "zeros"
            or 2 * p != d * (k - 1) or conv.in_channels % 32
        ):
            raise ValueError("Unsupported convolution")
        self.taps, self.dilation, self.padding = k, d, p
        self.channels = conv.in_channels
        weight = conv.weight.detach().float().permute(0, 2, 1).reshape(conv.out_channels, -1)
        self.linear = AmxLinear(weight, conv.bias)

    def forward(self, padded, frames):
        b, c = padded.shape[0], self.channels
        m = b * frames
        mp = -(-m // 16) * 16
        if self.linear.eight:
            raise RuntimeError("Time convolutions run on BF16 tiles")
        limbs = self.linear.room(mp)
        if not self.linear.lib.amx_prep_taps(
            m, mp, c, self.taps, self.dilation * c, frames, padded.shape[1],
            self.linear.limbs, padded.data_ptr(), limbs.data_ptr(),
        ):
            raise RuntimeError("AMX kernel rejected its inputs")
        return self.linear.product(limbs, m, mp, (b, frames))


class Projector(torch.nn.Module):
    """The alignment head's projector with channels-last frames underneath.

    Returns the stock (batch, channels, frames) shape as a view of (batch, frames,
    channels) memory, which BoundaryHead reads without a copy.
    """

    def __init__(self, original):
        super().__init__()
        e = original.encoder_projection
        self.encoder_projection = AmxLinear(e.weight.detach().float(), e.bias)
        self.subframe_embeddings = original.subframe_embeddings
        self.mel = TapConv(original.mel_projection)

    @staticmethod
    def usable(original):
        mel = original.mel_projection
        return (
            kernel() is not None
            and original.encoder_projection.in_features % 32 == 0
            and mel.in_channels % 32 == 0 and mel.groups == 1 and mel.stride == (1,)
            and 2 * mel.padding[0] == mel.dilation[0] * (mel.kernel_size[0] - 1)
        )

    def forward(self, hidden_states, input_features):
        frames = input_features.shape[1]
        h = self.encoder_projection(hidden_states)[:, :, None] + self.subframe_embeddings
        h = h.flatten(start_dim=1, end_dim=2)
        if h.shape[1] < frames:
            h = torch.nn.functional.pad(h, (0, 0, 0, frames - h.shape[1]))
        p = self.mel.padding
        features = torch.nn.functional.pad(input_features.float(), (0, 0, p, p)).contiguous()
        return (h[:, :frames] + self.mel(features, frames)).transpose(1, 2)


class BoundaryHead(torch.nn.Module):
    """The word boundary head on channels-last frames.

    Each block's masked GroupNorm writes the time-padded input of its dilated
    convolution, which reads its taps in place; the pointwise convolution is one
    product over frames. The classifier keeps the stock module.
    """

    def __init__(self, original):
        super().__init__()
        self.blocks = torch.nn.ModuleList()
        for block in original.blocks:
            unit = torch.nn.Module()
            unit.norm_weight = block.norm.weight.detach().float().contiguous()
            unit.norm_bias = block.norm.bias.detach().float().contiguous()
            unit.eps = float(block.norm.eps)
            unit.conv = TapConv(block.conv)
            unit.activation = block.activation
            pw = block.pointwise_conv
            unit.pointwise = AmxLinear(pw.weight.detach().float().reshape(pw.out_channels, -1), pw.bias)
            self.blocks.append(unit)
        self.classifier = original.classifier
        self.lib = kernel()

    @staticmethod
    def usable(original):
        if kernel() is None:
            return False
        for block in original.blocks:
            norm, conv, pw = block.norm, block.conv, block.pointwise_conv
            if (
                norm.num_groups != 1 or not norm.affine or conv.groups != 1
                or conv.stride != (1,) or conv.padding_mode != "zeros"
                or 2 * conv.padding[0] != conv.dilation[0] * (conv.kernel_size[0] - 1)
                or conv.in_channels % 32 or conv.in_channels != conv.out_channels
                or pw.kernel_size != (1,) or pw.groups != 1
            ):
                return False
        return True

    def forward(self, hidden_states, padding_mask=None):
        x = hidden_states.transpose(1, 2)
        if not x.is_contiguous() or x.dtype != torch.float32:
            x = x.float().contiguous()
        b, frames, c = x.shape
        if padding_mask is None:
            mask = torch.ones(b, frames)
        else:
            mask = padding_mask.float().contiguous()
        for unit in self.blocks:
            p = unit.conv.padding
            padded = torch.empty(b, frames + 2 * p, c)
            if not self.lib.head_norm(
                b, frames, c, x.data_ptr(), mask.data_ptr(), unit.norm_weight.data_ptr(),
                unit.norm_bias.data_ptr(), unit.eps, p, padded.data_ptr(),
            ):
                raise RuntimeError("Norm kernel rejected its inputs")
            h = unit.activation(unit.conv(padded, frames))
            x = x + unit.pointwise(h)
        return self.classifier(x.transpose(1, 2)).transpose(1, 2)


def reduce_precision(model):
    """Run AMX products with 4-bit or single-part BF16 weights on two activation parts.

    Opt-in. Activations keep two 8-bit digits of fixed point (4-bit weights) or a 16-bit
    significand (BF16 weights) instead of FP32's 24 bits, so results no longer track an
    FP32 product, in exchange for a third fewer tile products. Products with two-part
    BF16 weights keep three limbs. Returns the number of products changed.
    """
    changed = 0
    for module in model.modules():
        if isinstance(module, AmxLinear) and module.scales is not None:
            module.limbs = 2
            changed += 1
    return changed


def exact(layer):
    """Exact FP32 weight of a packed release layer, before its input rotation."""
    return layer.dequantize(torch.float32)


class FeedForward(torch.nn.Module):
    """SwiGLU feed-forward with one product for the gate and up projections."""

    def __init__(self, original, gate, up, down):
        super().__init__()
        self.width = gate.out_features
        weight = torch.cat([exact(gate), exact(up)])
        bias = None
        if gate.bias is not None or up.bias is not None:
            bias = torch.cat([gate.bias, up.bias])
        scales = torch.cat([gate.scales, up.scales])
        self.down = down
        self.act_fn = original.act_fn
        # With the SwiGLU in the first product's epilogue, its gate and up columns are
        # interleaved in 16-column blocks and its output is the second's digits.
        self.fused = (
            isinstance(down, AmxLinear)
            and down.eight
            and down.norm_weight is None
            and down.in_features == self.width
            and (isinstance(self.act_fn, torch.nn.SiLU) or type(self.act_fn).__name__ == "SiLUActivation")
        )
        if self.fused:
            order = torch.arange(2 * self.width).view(2, -1, 16).transpose(0, 1).flatten()
            weight, scales = weight[order], scales[order]
            bias = bias[order] if bias is not None else None
        # Chunks of whole 128-wide blocks of its output, two columns each.
        self.gate_up = AmxLinear(weight, bias, gate.hadamard_block, scales, NC)
        if self.fused and not self.gate_up.eight:
            raise ValueError("Expected 4-bit weights")

    def forward(self, x, to=None):
        first, down = self.gate_up, self.down
        if self.fused:
            digits, m, mp, shape = first.split(x)
            mid = down.room(mp, 1)
            if first.limbs != down.limbs or not first.lib.amx8_swiglu(
                m, mp, first.padded, first.in_features, digits.data_ptr(),
                first.packed.data_ptr(), first.scales.data_ptr(),
                first.bias.data_ptr() if first.bias is not None else None,
                int(down.hadamard > 1), mid.data_ptr(), first.nc, first.limbs,
            ):
                raise RuntimeError("AMX kernel rejected its inputs")
            return down.product(mid, m, mp, shape, to)
        both = first(x)
        gate, up = both[..., : self.width], both[..., self.width :]
        # The stock module computes act_fn(gate) * up. Reuse the product's storage.
        if isinstance(self.act_fn, torch.nn.SiLU) or type(self.act_fn).__name__ == "SiLUActivation":
            torch.nn.functional.silu(gate, inplace=True)
        else:
            gate.copy_(self.act_fn(gate))
        gate.mul_(up)
        return down(gate, to)


class Shared:
    """One product for several projections of the same input tensor.

    The stock attention projects one tensor three times in a row. The last slice
    clears the cache, so a later call never reuses another input's product.
    """

    def __init__(self, linear):
        self.linear = linear
        self.source = None
        self.value = None

    def __call__(self, x):
        if self.source is not x:
            self.value = self.linear(x)
            self.source = x
        return self.value

    def clear(self):
        self.source = self.value = None


class Slice(torch.nn.Module):
    def __init__(self, shared, start, stop, last=False):
        super().__init__()
        self.shared = shared
        self.start, self.stop, self.last = start, stop, last

    def forward(self, x):
        y = self.shared(x)[..., self.start : self.stop]
        if self.last:
            self.shared.clear()
        return y


class EncoderAttention(torch.nn.Module):
    """Encoder self-attention on one AMX product for q, k and v.

    A compiled pass applies the per-head RMS norms and the rotary embedding and writes
    each head contiguously, then SDPA and the output product run as in the stock
    module. `qkv` takes the block's attention norm with absorb_norm.
    """

    def __init__(self, original, qkv, o_proj):
        super().__init__()
        self.qkv, self.o_proj = qkv, o_proj
        self.heads, self.head_dim = original.config.num_attention_heads, original.head_dim
        self.scaling = original.scaling
        self.q_weight = original.q_norm.weight.detach().float().contiguous()
        self.k_weight = original.k_norm.weight.detach().float().contiguous()
        self.eps = float(original.q_norm.variance_epsilon)
        self.lib = _q4.kernel()

    @staticmethod
    def usable(original, qkv):
        config = getattr(original, "config", None)
        q_norm, k_norm = getattr(original, "q_norm", None), getattr(original, "k_norm", None)
        heads = getattr(config, "num_attention_heads", None)
        d = getattr(original, "head_dim", None)
        return (
            kernel() is not None
            and isinstance(qkv, AmxLinear)
            and getattr(config, "_attn_implementation", None) == "sdpa"
            and getattr(config, "num_key_value_heads", None) == heads
            and isinstance(d, int)
            and d % 32 == 0
            and d <= 256
            and qkv.out_features == 3 * heads * d
            and rms_norm(q_norm)
            and rms_norm(k_norm)
            and q_norm.variance_epsilon == k_norm.variance_epsilon
            and tuple(q_norm.weight.shape) == tuple(k_norm.weight.shape) == (d,)
            and not original.training
        )

    def forward(self, hidden_states, position_embeddings, attention_mask, to=None, **kwargs):
        b, t, _ = hidden_states.shape
        h, d = self.heads, self.head_dim
        cos, sin = position_embeddings
        if cos.shape != (1, t, d) or sin.shape != (1, t, d):
            raise RuntimeError("Unexpected rotary embedding shape")
        cos = cos.float().contiguous()
        sin = sin.float().contiguous()
        y = self.qkv(hidden_states).reshape(b * t, 3 * h * d)
        if y.stride(1) != 1:
            y = y.contiguous()
        q, k, v = (torch.empty(b, h, t, d) for _ in range(3))
        if not self.lib.attn_heads(
            b, t, h, h, d, y.data_ptr(), y.stride(0), self.q_weight.data_ptr(),
            self.k_weight.data_ptr(), self.eps, cos.data_ptr(), sin.data_ptr(), 0,
            q.data_ptr(), k.data_ptr(), v.data_ptr(),
        ):
            raise RuntimeError("Attention head kernel rejected its inputs")
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask, dropout_p=0.0, scale=self.scaling
        )
        out = out.transpose(1, 2).reshape(b, t, h * d)
        return self.o_proj(out, to), None


def fuse_projections(layers):
    """Replace same-input projections with slices of one AMX product."""
    return slices(Shared(fused(layers)), layers)


def fused(layers):
    """One AMX product for same-input projections, their outputs side by side."""
    weight = torch.cat([exact(l) for l in layers])
    if any(l.bias is not None for l in layers):
        bias = torch.cat(
            [l.bias if l.bias is not None else torch.zeros(l.out_features) for l in layers]
        )
    else:
        bias = None
    scales = torch.cat([l.scales for l in layers])
    return AmxLinear(weight, bias, layers[0].hadamard_block, scales).eval()


def slices(shared, layers):
    """Slice modules standing in for `layers`, called in order on one input."""
    out, start = [], 0
    for i, l in enumerate(layers):
        out.append(Slice(shared, start, start + l.out_features, i == len(layers) - 1))
        start += l.out_features
    return out


class Convolution(torch.nn.Module):
    """Conformer convolution module: two AMX products around one compiled pass.

    `pointwise1` and `pointwise2` are the folded pointwise products (AmxLinear).
    The pass between them computes GLU, the frame mask, the depthwise convolution,
    batch norm and SiLU on channels-last rows, so no transposed copy is made.
    """

    def __init__(self, original, pointwise1, pointwise2):
        super().__init__()
        dw, bn = original.depthwise_conv, original.norm
        c = dw.in_channels
        self.channels, self.kernel = c, dw.kernel_size[0]
        self.pointwise1, self.pointwise2 = pointwise1, pointwise2
        self.taps = dw.weight.detach().reshape(c, self.kernel).t().float().contiguous()
        self.bias = None if dw.bias is None else dw.bias.detach().float().contiguous()
        # torch's inference batch norm: x * (weight / sqrt(var + eps)) + (bias - mean * that)
        scale = bn.weight.detach().float() / torch.sqrt(bn.running_var.float() + bn.eps)
        self.scale = scale.contiguous()
        self.shift = (bn.bias.detach().float() - bn.running_mean.float() * scale).contiguous()
        self.lib = kernel()

    @staticmethod
    def usable(original, pointwise1, pointwise2):
        dw, bn = getattr(original, "depthwise_conv", None), getattr(original, "norm", None)
        act = getattr(original, "activation", None)
        return (
            kernel() is not None
            and isinstance(pointwise1, AmxLinear)
            and isinstance(pointwise2, AmxLinear)
            and isinstance(dw, torch.nn.Conv1d)
            and dw.groups == dw.in_channels == dw.out_channels
            and dw.in_channels % 16 == 0
            and dw.stride == (1,)
            and dw.dilation == (1,)
            and dw.padding_mode == "zeros"
            and dw.kernel_size[0] % 2 == 1
            and dw.padding == ((dw.kernel_size[0] - 1) // 2,)
            and isinstance(bn, torch.nn.BatchNorm1d)
            and bn.track_running_stats
            and bn.affine
            and (isinstance(act, torch.nn.SiLU) or type(act).__name__ == "SiLUActivation")
            and pointwise1.out_features == 2 * dw.in_channels
            and pointwise2.in_features == dw.in_channels
        )

    def forward(self, hidden_states, attention_mask=None, to=None):
        b, t, _ = hidden_states.shape
        c = self.channels
        h = self.pointwise1(hidden_states)
        if attention_mask is None:
            keep = torch.ones(b, t, dtype=torch.uint8)
        else:
            # Stock: frames with no valid position along dim 2 are zeroed.
            valid = attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0.0
            keep = valid.any(dim=2).reshape(b, t).to(torch.uint8).contiguous()
        h = h.contiguous()
        tmp = torch.empty(b, t, c)
        mid = torch.empty(b, t, c)
        ok = self.lib.block_conv(
            b, t, c, self.kernel, h.data_ptr(), keep.data_ptr(), self.taps.data_ptr(),
            self.bias.data_ptr() if self.bias is not None else None,
            self.scale.data_ptr(), self.shift.data_ptr(), tmp.data_ptr(), mid.data_ptr(),
        )
        if not ok:
            raise RuntimeError("Convolution kernel rejected its inputs")
        return self.pointwise2(mid, to)


def rms_norm(module):
    return type(module).__name__.endswith("RMSNorm") and hasattr(module, "variance_epsilon")


def absorb_norms(block):
    """Move each RMS norm of a forked encoder block into the product that follows it.

    The block keeps the unnormalized input as its residual, so only the norm's
    output changes hands. A replaced norm becomes an identity.
    """
    for norm, user in (
        ("norm_feed_forward1", "feed_forward1"),
        ("norm_feed_forward2", "feed_forward2"),
    ):
        ff = getattr(block, user, None)
        if isinstance(ff, FeedForward) and rms_norm(getattr(block, norm, None)):
            ff.gate_up.absorb_norm(getattr(block, norm))
            setattr(block, norm, torch.nn.Identity())
    conv = getattr(block, "conv", None)
    if isinstance(conv, Convolution) and rms_norm(getattr(block, "norm_conv", None)):
        conv.pointwise1.absorb_norm(block.norm_conv)
        block.norm_conv = torch.nn.Identity()
    attn = getattr(block, "self_attn", None)
    if isinstance(attn, EncoderAttention) and rms_norm(getattr(block, "norm_self_att", None)):
        attn.qkv.absorb_norm(block.norm_self_att)
        block.norm_self_att = torch.nn.Identity()
    q = getattr(attn, "q_proj", None)
    if isinstance(q, Slice) and rms_norm(getattr(block, "norm_self_att", None)):
        q.shared.linear.absorb_norm(block.norm_self_att)
        block.norm_self_att = torch.nn.Identity()


def sums_in_place(block):
    """Whether `block` holds only modules of this file whose output products take a Sum."""
    kinds = {
        "feed_forward1": (FeedForward, "down"), "self_attn": (EncoderAttention, "o_proj"),
        "conv": (Convolution, "pointwise2"), "feed_forward2": (FeedForward, "down"),
    }
    norms = ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2")
    names = ["self", "hidden_states", "attention_mask", "conv_mask", "position_embeddings", "kwargs"]
    return (
        list(inspect.signature(type(block).forward).parameters) == names
        and all(isinstance(getattr(block, n, None), torch.nn.Identity) for n in norms)
        and all(
            isinstance(getattr(block, n, None), kind)
            and isinstance(getattr(getattr(block, n), last), AmxLinear)
            and getattr(getattr(block, n), last).sums
            for n, (kind, last) in kinds.items()
        )
    )


@lru_cache(maxsize=None)
def summing(cls):
    """A subclass of the encoder block whose residual sums are made by the products that
    end its modules, in one tensor. It stays an instance of `cls`, by which transformers
    finds the blocks whose outputs to record."""

    def forward(self, hidden_states, attention_mask=None, conv_mask=None,
                position_embeddings=None, **kwargs):
        x = hidden_states
        if not x.is_contiguous() or x.dtype != torch.float32:
            x = x.float().contiguous()
        # The caller may keep the input, so the first sum goes to a new tensor.
        y = torch.empty(x.shape)
        self.feed_forward1(x, Sum(x, 0.5, y))
        self.self_attn(
            hidden_states=y, position_embeddings=position_embeddings,
            attention_mask=attention_mask, to=Sum(y, 1.0, y), **kwargs,
        )
        self.conv(y, attention_mask=conv_mask, to=Sum(y, 1.0, y))
        return self.feed_forward2(y, Sum(y, 0.5, y))

    forward.__doc__ = cls.forward.__doc__
    return type(cls.__name__, (cls,), {"forward": forward, "__module__": cls.__module__})


def fusable(layers):
    return (
        kernel() is not None
        and all(isinstance(l, runtime.PackedQuantLinear) and _q4.usable(l) for l in layers)
        and len({(l.in_features, l.hadamard_block) for l in layers}) == 1
    )
