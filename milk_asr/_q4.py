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

# Rows for the products that read the packed weights: on AVX-512, and on 8-bit AMX tiles.
ROWS = 8
TILE_ROWS = 10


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
    lib.q4_linear.argtypes = (
        [ct.c_int] * 3 + [ct.c_void_p, ct.c_long, ct.c_int] + [ct.c_void_p] * 4
    )
    lib.q4_linear.restype = ct.c_int
    lib.attn_decode.argtypes = (
        [ct.c_int] * 5 + [ct.c_void_p, ct.c_long, ct.c_long]
        + ([ct.c_void_p] + [ct.c_long] * 3) * 2
        + [ct.c_void_p, ct.c_long, ct.c_long, ct.c_float, ct.c_void_p]
    )
    lib.attn_decode.restype = ct.c_int
    lib.q4_vnni.argtypes = (
        [ct.c_int] * 3 + [ct.c_void_p, ct.c_long, ct.c_int] + [ct.c_void_p] * 4
    )
    lib.q4_vnni.restype = ct.c_int
    lib.rms_rows.argtypes = [ct.c_int] * 2 + [ct.c_void_p, ct.c_long, ct.c_void_p, ct.c_float, ct.c_void_p]
    lib.rms_rows.restype = ct.c_int
    lib.attn_heads.argtypes = (
        [ct.c_int] * 5 + [ct.c_void_p, ct.c_long] + [ct.c_void_p] * 2 + [ct.c_float]
        + [ct.c_void_p] * 2 + [ct.c_long] + [ct.c_void_p] * 3
    )
    lib.attn_heads.restype = ct.c_int
    return lib


@lru_cache(maxsize=1)
def vnni():
    """Whether q4_vnni can run: AVX-512 with byte operations and 8-bit dot products."""
    try:
        flags = set(Path("/proc/cpuinfo").read_text().split())
    except OSError:
        return False
    return kernel() is not None and {"avx512bw", "avx512_vnni"} <= flags


def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """Attention for transformers' interface. A decoding step's single query row per
    head runs in one compiled loop; anything else uses the stock SDPA function. With
    one query row, the stock function attends to every unmasked key, as here."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    lib = kernel()
    b, h, q_len, d = query.shape
    mask = attention_mask
    if (
        lib is None
        or q_len != 1
        or dropout
        or kwargs.get("sliding_window")
        or kwargs.get("softcap") is not None
        or kwargs.get("position_bias") is not None
        or kwargs.get("output_attentions")
        or query.dtype != torch.float32
        or key.dtype != torch.float32
        or value.dtype != torch.float32
        or key.shape[0] != b
        or value.shape[:3] != key.shape[:3]
        or key.shape[3] != d
        or value.shape[3] != d
        or h % key.shape[1]
        or d % 16
        or d > 256
        or query.stride(3) != 1
        or key.stride(3) != 1
        or value.stride(3) != 1
        or (
            mask is not None
            and (mask.dtype != torch.bool or mask.dim() != 4 or mask.shape[1:3] != (1, 1)
                 or mask.shape[0] not in (1, b) or mask.shape[3] != key.shape[2])
        )
    ):
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs
        )
    if scaling is None:
        scaling = d**-0.5
    t = key.shape[2]
    out = torch.empty(b, 1, h, d)
    mptr, mb, mt = None, 0, 0
    if mask is not None:
        m = mask.view(torch.uint8)
        mptr, mb, mt = m.data_ptr(), m.stride(0) if m.shape[0] == b else 0, m.stride(3)
    ok = lib.attn_decode(
        b, h, key.shape[1], t, d,
        query.data_ptr(), query.stride(0), query.stride(1),
        key.data_ptr(), key.stride(0), key.stride(1), key.stride(2),
        value.data_ptr(), value.stride(0), value.stride(1), value.stride(2),
        mptr, mb, mt, scaling, out.data_ptr(),
    )
    if not ok:
        raise RuntimeError("Attention kernel rejected its inputs")
    return out, None


def pack(qweight, n, k):
    """Reorder release nibbles so each 64-byte group expands without shuffles."""
    q = runtime._unpack_nbit(qweight, 4, n * k).to(torch.uint8).reshape(n, k // 128, 2, 64)
    return (q[:, :, 0] | (q[:, :, 1] << 4)).contiguous()


def pack_vnni(packed, scales):
    """Weights and scales for q4_vnni from `pack` output: per 16 outputs and group,
    vector j byte 4i + c holds inputs 8j + c (low nibble) and 8j + 4 + c of output i."""
    n, groups, _ = packed.shape
    q = torch.stack([packed & 15, packed >> 4], 2).view(n // 16, 16, groups, 16, 2, 4)
    weights = (q[..., 0, :] | (q[..., 1, :] << 4)).permute(0, 2, 3, 1, 4).contiguous()
    return weights, scales.float().view(n // 16, 16, groups).transpose(1, 2).contiguous()


def pack_tiles(packed, scales):
    """Weights and scales for amx8_rows from `pack` output: per 16 outputs and group,
    vector j byte 4i + c holds inputs 16c + j (low nibble) and 64 + 16c + j of output i."""
    n, groups, _ = packed.shape
    q = packed.view(n // 16, 16, groups, 4, 16).permute(0, 2, 4, 1, 3).contiguous()
    return q, scales.float().view(n // 16, 16, groups).transpose(1, 2).contiguous()


class Q4Linear(torch.nn.Module):
    def __init__(self, qweight, scales, dense, bias, hadamard, wide=None, packed=None):
        super().__init__()
        self.out_features, self.in_features = dense.shape
        if packed is None:
            packed = pack(qweight, self.out_features, self.in_features)
        # A few rows use the fastest product this CPU has: 8-bit AMX tiles, else 8-bit
        # dot products (VNNI), else FP32. VNNI leaves rows that are not finite to FP32.
        from . import _amx

        self.amx = _amx.kernel() if self.out_features % 16 == 0 else None
        self.tiles = self.vnni = self.packed = self.scales = None
        if self.amx is not None:
            self.tiles = pack_tiles(packed, scales)
        else:
            self.packed, self.scales = packed, scales.float().contiguous()
            if vnni() and self.out_features % 16 == 0:
                self.vnni = pack_vnni(packed, self.scales)
        # More rows than that: `wide` if given (exact weights on AMX), else `dense`.
        self.wide = wide
        self.dense = None if wide is not None else dense
        self.bias = None if bias is None else bias.detach().float().contiguous()
        self.hadamard = hadamard
        self.lib = kernel()

    def forward(self, x):
        shape = x.shape[:-1]
        rows = x.reshape(-1, self.in_features)
        limit = TILE_ROWS if self.tiles is not None else ROWS
        if rows.shape[0] > limit or x.dtype != torch.float32:
            if self.wide is not None:
                return self.wide(x)
            return F.linear(x, self.dense, self.bias)
        if rows.stride(1) != 1:
            rows = rows.contiguous()
        m = rows.shape[0]
        y = torch.empty(m, self.out_features)
        bias = self.bias.data_ptr() if self.bias is not None else None

        def run(product, weights):
            return product(
                m, self.out_features, self.in_features, rows.data_ptr(), rows.stride(0),
                int(self.hadamard > 1), weights[0].data_ptr(), weights[1].data_ptr(), bias,
                y.data_ptr(),
            )

        if self.tiles is not None:
            ok = run(self.amx.amx8_rows, self.tiles)
        else:
            ok = self.vnni is not None and run(self.lib.q4_vnni, self.vnni)
            ok = ok or run(self.lib.q4_linear, (self.packed, self.scales))
        if not ok:
            raise RuntimeError("4-bit kernel rejected its inputs")
        return y.view(*shape, self.out_features)


def fuse(layers, wide=None):
    """One Q4Linear for same-input release layers, outputs concatenated in order.

    `wide`, if given, maps (weight, bias, hadamard, scales) to the product for inputs
    of more than ROWS rows. Each output row is computed as in its own layer.
    """
    n = sum(l.out_features for l in layers)
    k = layers[0].in_features
    packed = torch.cat([pack(l.qweight, l.out_features, k) for l in layers])
    scales = torch.cat([l.scales for l in layers])
    bias = None
    if any(l.bias is not None for l in layers):
        bias = torch.cat(
            [l.bias if l.bias is not None else torch.zeros(l.out_features) for l in layers]
        )
    block = layers[0].hadamard_block
    weights = [l.dequantize(torch.float32) for l in layers]
    big = None
    if wide is not None:
        big = wide(torch.cat(weights), bias, block, scales)
        dense = torch.empty(n, k, device="meta")
    else:
        dense = torch.cat(
            [runtime._apply_block_hadamard(w, block) if block > 1 else w for w in weights]
        )
    return Q4Linear(None, scales, dense, bias, block, big, packed=packed).eval()


class CrossAttention(torch.nn.Module):
    """Decoder cross-attention with a short path for decoding steps.

    Once the cache holds this layer's encoder keys and values, a step runs the query
    product, its per-head norm, `attention` and the output product, as the stock
    module does without its per-call bookkeeping. The first call, which projects the
    encoder frames, runs the stock module.
    """

    def __init__(self, original):
        super().__init__()
        self.original = original
        self.layer_idx = original.layer_idx
        self.head_dim = original.head_dim
        self.scaling = original.scaling

    @staticmethod
    def usable(original, implementation):
        """`implementation`: the attention name that resolves to `attention`."""
        return (
            kernel() is not None
            and type(original).__name__ == "CohereAsrV2CrossAttention"
            and getattr(original.config, "_attn_implementation", None) == implementation
            and isinstance(getattr(original, "head_dim", None), int)
            and not original.training
        )

    def forward(self, hidden_states, encoder_hidden_states=None, attention_mask=None,
                cache=None, **kwargs):
        stock = self.original
        if cache is None or not cache.is_updated.get(self.layer_idx):
            return stock(
                hidden_states, encoder_hidden_states=encoder_hidden_states,
                attention_mask=attention_mask, cache=cache, **kwargs,
            )
        layer = cache.cross_attention_cache.layers[self.layer_idx]
        b, t = hidden_states.shape[:-1]
        q = stock.q_proj(hidden_states).view(b, t, -1, self.head_dim)
        q = stock.q_norm(q).transpose(1, 2)
        out, weights = attention(
            stock, q, layer.keys, layer.values, attention_mask, dropout=0.0,
            scaling=self.scaling, **kwargs,
        )
        return stock.o_proj(out.reshape(b, t, -1).contiguous()), weights


class DecoderAttention(torch.nn.Module):
    """Decoder self-attention on one 4-bit product for q, k and v.

    One compiled pass applies the per-head RMS norms and the rotary embedding and
    writes each head contiguously. The cache update and attention then run as in the
    stock module, with `attention` for decoding steps.
    """

    def __init__(self, original, qkv, o_proj):
        super().__init__()
        config = original.config
        self.qkv, self.o_proj = qkv, o_proj
        self.layer_idx = original.layer_idx
        self.heads, self.kv_heads = config.num_attention_heads, config.num_key_value_heads
        self.head_dim = original.head_dim
        self.num_key_value_groups = original.num_key_value_groups
        self.scaling = original.scaling
        self.is_causal = original.is_causal
        self.sliding_window = original.sliding_window
        self.q_weight = original.q_norm.weight.detach().float().contiguous()
        self.k_weight = original.k_norm.weight.detach().float().contiguous()
        self.eps = float(original.q_norm.variance_epsilon)
        self.lib = kernel()

    @staticmethod
    def usable(original, qkv):
        config = getattr(original, "config", None)
        q_norm, k_norm = getattr(original, "q_norm", None), getattr(original, "k_norm", None)
        heads = getattr(config, "num_attention_heads", None)
        kv_heads = getattr(config, "num_key_value_heads", None)
        d = getattr(original, "head_dim", None)
        norm = lambda m: type(m).__name__.endswith("RMSNorm") and hasattr(m, "variance_epsilon")
        return (
            kernel() is not None
            and isinstance(qkv, Q4Linear)
            and getattr(config, "_attn_implementation", None) == "sdpa"
            and isinstance(d, int)
            and d % 32 == 0
            and d <= 256
            and isinstance(heads, int)
            and isinstance(kv_heads, int)
            and heads % kv_heads == 0
            and qkv.out_features == (heads + 2 * kv_heads) * d
            and norm(q_norm)
            and norm(k_norm)
            and q_norm.variance_epsilon == k_norm.variance_epsilon
            and tuple(q_norm.weight.shape) == tuple(k_norm.weight.shape) == (d,)
            and getattr(original, "sliding_window", None) is None
            and not original.training
        )

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        cache = cache.self_attention_cache if cache is not None else None
        b, t, _ = hidden_states.shape
        h, hkv, d = self.heads, self.kv_heads, self.head_dim
        cos, sin = position_embeddings
        if (
            cos.dim() != 3
            or cos.shape != sin.shape
            or cos.shape[0] not in (1, b)
            or cos.shape[1:] != (t, d)
        ):
            raise RuntimeError("Unexpected rotary embedding shape")
        cos = cos.float().contiguous()
        sin = sin.float().contiguous()
        y = self.qkv(hidden_states).reshape(b * t, -1)
        if y.stride(1) != 1:
            y = y.contiguous()
        q = torch.empty(b, h, t, d)
        k, v = torch.empty(b, hkv, t, d), torch.empty(b, hkv, t, d)
        if not self.lib.attn_heads(
            b, t, h, hkv, d, y.data_ptr(), y.stride(0), self.q_weight.data_ptr(),
            self.k_weight.data_ptr(), self.eps, cos.data_ptr(), sin.data_ptr(),
            t * d if cos.shape[0] > 1 else 0, q.data_ptr(), k.data_ptr(), v.data_ptr(),
        ):
            raise RuntimeError("Attention head kernel rejected its inputs")
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx, kwargs=kwargs)
        out, _ = attention(
            self, q, k, v, attention_mask, dropout=0.0, scaling=self.scaling,
            sliding_window=self.sliding_window, **kwargs,
        )
        out = out.reshape(b, t, -1).contiguous()
        return self.o_proj(out), None


class RowNorm(torch.nn.Module):
    """An RMS norm over the last dimension in one compiled call.

    Decoding steps normalize a few rows at a time, where the stock module's eight
    tensor operations cost more than the arithmetic.
    """

    def __init__(self, original):
        super().__init__()
        self.weight = original.weight.detach().float().contiguous()
        self.eps = float(original.variance_epsilon)
        self.lib = kernel()

    @staticmethod
    def usable(original):
        weight = getattr(original, "weight", None)
        return (
            kernel() is not None
            and type(original).__name__.endswith("RMSNorm")
            and hasattr(original, "variance_epsilon")
            and isinstance(weight, torch.Tensor)
            and weight.dim() == 1
            and weight.numel() % 16 == 0
            and weight.dtype == torch.float32
        )

    def forward(self, hidden_states):
        if hidden_states.dtype != torch.float32:
            raise RuntimeError("RowNorm takes FP32 inputs")
        d = self.weight.numel()
        rows = hidden_states.reshape(-1, d)
        if rows.stride(1) != 1:
            rows = rows.contiguous()
        out = torch.empty(hidden_states.shape)
        if not self.lib.rms_rows(
            rows.shape[0], d, rows.data_ptr(), rows.stride(0), self.weight.data_ptr(),
            self.eps, out.data_ptr(),
        ):
            raise RuntimeError("RMS norm kernel rejected its inputs")
        return out


class FeedForward(torch.nn.Module):
    """Decoder SwiGLU with one product for the gate and up projections."""

    def __init__(self, original, gate_up, down, width):
        super().__init__()
        self.gate_up, self.down, self.width = gate_up, down, width
        self.act_fn = original.act_fn

    def forward(self, x):
        both = self.gate_up(x)
        gate, up = both[..., : self.width], both[..., self.width :]
        # Stock: act_fn(gate) * up, with the same values in new tensors.
        if isinstance(self.act_fn, torch.nn.SiLU) or type(self.act_fn).__name__ == "SiLUActivation":
            F.silu(gate, inplace=True)
        else:
            gate.copy_(self.act_fn(gate))
        gate.mul_(up)
        return self.down(gate)


def fusable(layers):
    return (
        kernel() is not None
        and all(isinstance(l, runtime.PackedQuantLinear) and usable(l) for l in layers)
        and len({(l.in_features, l.hadamard_block) for l in layers}) == 1
    )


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
