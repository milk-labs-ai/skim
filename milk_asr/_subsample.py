"""Channels-last encoder subsampling for CPU batches.

The stock module runs its 3x3 convolutions in NCHW. On CPU the single-channel
first layer and the 256-group depthwise layers are much slower there than the
matrix products around them. This module computes the same layers, masks and
activations in channels-last order. Results differ from the stock module only
by FP32 rounding.

With the AMX kernel, compiled loops run the 3x3 layers (sub.cpp) and AMX tiles run
the pointwise layers and the output projection, whose BF16 release weights are
exact in one part. The output projection's inputs are reordered to read
channels-last rows without a transpose.
"""

import torch
import torch.nn.functional as F
from torch import nn

from . import _amx


class ChannelsLastSubsampler(nn.Module):
    def __init__(self, original):
        super().__init__()
        layers = list(original.layers)
        first, rest = layers[0], layers[1:]
        if not (
            isinstance(first, nn.Conv2d)
            and first.in_channels == 1
            and first.kernel_size == (3, 3)
            and first.stride == (2, 2)
            and first.padding == (1, 1)
            and first.dilation == (1, 1)
        ):
            raise ValueError("Unexpected subsampling layout")
        self.original = original
        self.channels = first.out_channels
        # (9, C): rows follow the 3x3 window in row-major order.
        self.first_weight = first.weight.reshape(self.channels, 9).t().contiguous()
        self.first_bias = first.bias
        self.first = first
        self.rest = nn.ModuleList()
        for layer in rest:
            if isinstance(layer, nn.Conv2d):
                clone = nn.Conv2d(
                    layer.in_channels,
                    layer.out_channels,
                    layer.kernel_size,
                    layer.stride,
                    layer.padding,
                    layer.dilation,
                    layer.groups,
                    layer.bias is not None,
                    device="meta",
                )
                clone.weight = nn.Parameter(
                    layer.weight.contiguous(memory_format=torch.channels_last),
                    requires_grad=False,
                )
                clone.bias = layer.bias
                self.rest.append(clone.eval())
            else:
                self.rest.append(layer)
        self.linear = original.linear
        self.fast = self._compiled(layers)
        # Registered so that walks over the model's modules reach the AMX products.
        if self.fast is not None:
            self.products = nn.ModuleList([stage[3] for stage in self.fast[2]] + [self.fast[4]])

    def _compiled(self, layers):
        """Kernel operands, or None when the layout differs from the release's."""
        lib = _amx.kernel()
        c = self.channels
        if lib is None or c % 16 or self.linear.in_features % c:
            return None
        silu = lambda m: self.inplace(m)
        depthwise = lambda m: (
            isinstance(m, nn.Conv2d)
            and m.in_channels == m.out_channels == m.groups == c
            and m.kernel_size == (3, 3)
            and m.stride == (2, 2)
            and m.padding == (1, 1)
            and m.dilation == (1, 1)
            and m.bias is not None
        )
        pointwise = lambda m: (
            isinstance(m, nn.Conv2d)
            and m.in_channels == m.out_channels == c
            and m.kernel_size == (1, 1)
            and m.stride == (1, 1)
            and m.groups == 1
        )
        rest = layers[1:]
        if layers[0].bias is None or not rest or not silu(rest[0]) or (len(rest) - 1) % 3:
            return None
        stages = []
        for i in range(1, len(rest), 3):
            dw, pw, act = rest[i : i + 3]
            if not (depthwise(dw) and pointwise(pw) and silu(act)):
                return None
            taps = dw.weight.detach().reshape(c, 9).t().float().contiguous()
            proj = _amx.AmxLinear(pw.weight.detach().reshape(c, c), pw.bias)
            stages.append((dw, taps, dw.bias.detach().float().contiguous(), proj))
        width = self.linear.in_features // c
        # Stock rows are (channel, freq). Channels-last rows are (freq, channel).
        weight = self.linear.weight.detach().reshape(-1, c, width).transpose(1, 2)
        out = _amx.AmxLinear(weight.reshape(-1, c * width), self.linear.bias)
        first = self.first_weight.float().contiguous(), self.first_bias.detach().float().contiguous()
        return lib, first, stages, width, out

    def _forward_compiled(self, x, lengths):
        lib, (w1, b1), stages, width, out = self.fast
        b, t, f = x.shape
        c = self.channels
        x = x.contiguous()
        len1 = self.original._get_output_length(lengths, self.first)
        dw, taps, bias, proj = stages[0]
        len2 = self.original._get_output_length(len1, dw)
        t1, f1 = (t - 1) // 2 + 1, (f - 1) // 2 + 1
        t2, f2 = (t1 - 1) // 2 + 1, (f1 - 1) // 2 + 1
        h = torch.empty(b, t2, f2, c)
        n1 = len1.to(torch.int32).contiguous()
        n2 = len2.to(torch.int32).contiguous()
        ok = lib.sub_front(
            b, t, f, c, x.data_ptr(), n1.data_ptr(), n2.data_ptr(),
            w1.data_ptr(), b1.data_ptr(), taps.data_ptr(), bias.data_ptr(), h.data_ptr(),
        )
        lengths, rows, freq = len2, t2, f2
        for i, (dw, taps, bias, proj) in enumerate(stages):
            if i:
                lengths = self.original._get_output_length(lengths, dw)
                n = lengths.to(torch.int32).contiguous()
                rows, freq = (rows - 1) // 2 + 1, (freq - 1) // 2 + 1
                nxt = torch.empty(b, rows, freq, c)
                ok = ok and lib.sub_depthwise(
                    b, h.shape[1], h.shape[2], c, h.data_ptr(), n.data_ptr(),
                    taps.data_ptr(), bias.data_ptr(), nxt.data_ptr(),
                )
                h = nxt
            n = lengths.to(torch.int32).contiguous()
            h = proj(h.view(-1, c)).view(b, rows, freq, c)
            ok = ok and lib.sub_mask_silu(b, rows, freq * c, h.data_ptr(), n.data_ptr())
        if not ok or freq != width:
            raise RuntimeError("Subsampling kernel rejected its inputs")
        return out(h.view(b, rows, freq * c))

    @staticmethod
    def inplace(layer):
        # Same SiLU kernel without allocating another full-resolution tensor.
        return isinstance(layer, nn.SiLU) or type(layer).__name__ == "SiLUActivation"

    def _conv1(self, x):
        # x: (B, T, F) masked features -> (B, C, T', F') stored channels-last.
        b, t, f = x.shape
        p = F.pad(x, (1, 1, 1, 1))
        th, fw = (t - 1) // 2 + 1, (f - 1) // 2 + 1
        sb, st, sf = p.stride()
        cols = p.as_strided((b, th, fw, 3, 3), (sb, 2 * st, 2 * sf, st, sf))
        cols = cols.reshape(b * th * fw, 9)
        y = torch.addmm(self.first_bias, cols, self.first_weight)
        return y.view(b, th, fw, self.channels).permute(0, 3, 1, 2)

    def forward(self, input_features, attention_mask=None):
        if attention_mask is None or input_features.dtype != torch.float32:
            return self.original(input_features, attention_mask)
        x = input_features * attention_mask[:, :, None].to(input_features.dtype)
        lengths = attention_mask.sum(-1)
        if self.fast is not None:
            return self._forward_compiled(x, lengths)
        h = self._conv1(x)
        lengths = self.original._get_output_length(lengths, self.first)
        h *= (torch.arange(h.shape[2]) < lengths[:, None])[:, None, :, None]
        for layer in self.rest:
            if isinstance(layer, nn.Conv2d):
                h = layer(h)
                lengths = self.original._get_output_length(lengths, layer)
                h *= (torch.arange(h.shape[2]) < lengths[:, None])[:, None, :, None]
            elif self.inplace(layer):
                F.silu(h, inplace=True)
            else:
                h = layer(h)
        h = h.transpose(1, 2).reshape(h.shape[0], h.shape[2], -1)
        return self.linear(h)
