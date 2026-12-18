"""Experimental CPU-only Skim 0.5.3 offline inference."""

from copy import copy
import torch
from milk_asr import runtime
from adapter import run


class OneProjection(torch.nn.Module):
    """Local to one batch. A new encoder output invalidates the saved projection."""

    def __init__(self, original):
        super().__init__()
        self.original = original
        self.source = None
        self.calls = 0
        self.hits = 0

    def forward(self, x):
        self.calls += 1
        if self.source is x:
            self.hits += 1
        else:
            self.value = self.original(x)
            self.source = x
        return self.value


def fork(module):
    child = copy(module)
    child._modules = module._modules.copy()
    return child


def projected(model):
    target = fork(model)
    target.model = fork(model.model)
    target.model.multi_modal_projector = OneProjection(
        model.model.multi_modal_projector
    )
    return target


@torch.inference_mode()
def fold(model):
    """Copy only affected module branches. Keep release weights unchanged."""
    if isinstance(model, runtime.PackedQuantLinear) and model.hadamard_block > 1:
        w = model.dequantize(torch.float32)
        block = model.hadamard_block
        if w.shape[1] % block:
            return model
        # Original linear applies H to x before multiplying by W^T.
        # The symmetric, block diagonal H can instead be applied to W once.
        effective = runtime._apply_block_hadamard(w, block)
        if model.inv_scale is not None:
            effective.mul_(model.inv_scale)
        layer = torch.nn.Linear(w.shape[1], w.shape[0], bias=False, device="meta")
        layer.weight = torch.nn.Parameter(effective, requires_grad=False)
        layer.bias = model.bias
        return layer.eval()
    result = fork(model)
    for name, module in model.named_children():
        setattr(result, name, fold(module))
    return result


@torch.inference_mode()
def process(model, proc, xs, size=4, reuse=True, timestamps=True):
    ids = sorted(range(len(xs)), key=lambda i: len(xs[i]))
    output = [None] * len(ids)
    for start in range(0, len(ids), size):
        indices = ids[start : start + size]
        target = projected(model) if reuse else model
        result = run("skim", target, proc, [xs[i] for i in indices], timestamps=timestamps)
        for i, row in zip(indices, result, strict=True):
            output[i] = row
    return output
