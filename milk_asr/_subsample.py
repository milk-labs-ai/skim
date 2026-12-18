"""Channels-last encoder subsampling for CPU batches.

The stock module runs its 3x3 convolutions in NCHW. On CPU the single-channel
first layer and the 256-group depthwise layers are much slower there than the
matrix products around them. This module computes the same layers, masks and
activations in channels-last order. Results differ from the stock module only
by FP32 rounding.
"""

import torch
import torch.nn.functional as F
from torch import nn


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
