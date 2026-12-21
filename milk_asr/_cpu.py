"""CPU inference with one cached projection per request."""

from copy import copy
from functools import lru_cache
import inspect
import multiprocessing as mp
import torch
from . import _amx, _q4, policy, runtime
from ._capture import Capture
from ._subsample import ChannelsLastSubsampler
from transformers import AttentionInterface

# Attention function name for folded decoder attention modules.
DECODE_ATTENTION = "skim_cpu_decode"


def run(model, proc, audio, timestamps):
    view = Capture(model)
    target = view if timestamps else model
    first = runtime.transcribe_batch(target, proc, audio, details=True)
    texts, routes = [], []
    for wav, result in zip(audio, first, strict=True):
        retry = None
        if policy.needs_beam(result):
            retry = policy.decode(
                model, proc, [wav], "verbatim", policy.BEAMS, details=True
            )[0]
        text, source = policy.select(proc, result, retry)
        texts.append(text)
        routes.append(source)
    if not timestamps:
        return [(t, r, []) for t, r in zip(texts, routes, strict=True)]
    enc, feat, mask = view.inputs
    logits = model.get_alignment_logits(enc, feat, mask)
    aligned = proc.align_word_timestamps(texts, logits, mask, language="en")
    if any(a["alignment_error"] or a["unaligned_words"] for a in aligned):
        raise RuntimeError(
            "Incomplete word alignment. Inspect the recording or set timestamps=False."
        )
    return [(t, r, a["chunks"]) for t, r, a in zip(texts, routes, aligned, strict=True)]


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


class LastPositions(torch.nn.Module):
    """The output head, for only the positions `keep` names while it is set."""

    def __init__(self, head):
        super().__init__()
        self.head = head
        self.keep = 0

    def forward(self, hidden_states):
        keep = self.keep
        if isinstance(keep, int):
            if keep:
                hidden_states = hidden_states[:, -keep:, :]
        else:
            hidden_states = hidden_states[:, keep, :]
        return self.head(hidden_states)


@lru_cache(maxsize=None)
def keeps_last(cls):
    """A subclass whose forward takes `logits_to_keep`, as other generation models do.

    Generation reads only the last position's logits. With the argument in the
    signature, generate passes 1, and the prompt step projects one row per item
    through the output head instead of the whole prompt.
    """
    base = cls.forward

    def forward(self, *args, logits_to_keep=0, **kwargs):
        self.proj_out.keep = logits_to_keep
        try:
            return base(self, *args, **kwargs)
        finally:
            self.proj_out.keep = 0

    signature = inspect.signature(base)
    params = list(signature.parameters.values())
    extra = inspect.Parameter("logits_to_keep", inspect.Parameter.KEYWORD_ONLY, default=0)
    rest = [p for p in params if p.kind is not p.VAR_KEYWORD]
    var = [p for p in params if p.kind is p.VAR_KEYWORD]
    forward.__signature__ = signature.replace(parameters=rest + [extra] + var)
    forward.__doc__ = base.__doc__
    return type(cls.__name__, (cls,), {"forward": forward, "__module__": cls.__module__})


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
def fold(model, path=""):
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
        if (
            path.startswith(("model.encoder.", "model.multi_modal_projector."))
            and _amx.kernel() is not None
            and _q4.usable(model)
        ):
            # Exact weight parts on AMX tiles. The rotation moves back to the input.
            return _amx.AmxLinear(w, model.bias, block, model.scales).eval()
        if path.startswith("model.decoder.") and _q4.usable(model):
            # Decoding steps stream the packed bytes. Larger inputs, such as the
            # prompt and encoder states, use exact weights on AMX or `effective`.
            wide = None
            if _amx.kernel() is not None:
                wide = _amx.AmxLinear(w, model.bias, block, model.scales).eval()
            return _q4.Q4Linear(
                model.qweight, model.scales, effective, model.bias, block, wide
            ).eval()
        layer = torch.nn.Linear(w.shape[1], w.shape[0], bias=False, device="meta")
        layer.weight = torch.nn.Parameter(effective, requires_grad=False)
        layer.bias = model.bias
        return layer.eval()
    if path.startswith("model.decoder.") and _q4.RowNorm.usable(model):
        return _q4.RowNorm(model).eval()
    if isinstance(model, runtime.PackedQuantTiedLMHead):
        wide = None
        if _amx.kernel() is not None:
            wide = lambda w, b, h, s: _amx.AmxLinear(w, b, h, s).eval()
        return _q4.head(model, wide)
    if path == "alignment_head.word_boundary_head." and _amx.BoundaryHead.usable(model):
        return _amx.BoundaryHead(model).eval()
    if path == "alignment_head.projector." and _amx.Projector.usable(model):
        return _amx.Projector(model).eval()
    if (
        path.startswith("alignment_head.")
        and _amx.kernel() is not None
        and not path.endswith(".classifier.")
    ):
        if type(model).__name__ == "CohereAsrV2EncoderCTCHead":
            return _amx.AmxTimeHead(model).eval()
        if isinstance(model, torch.nn.Conv1d):
            return _amx.AmxConv1d(model).eval()
        if isinstance(model, torch.nn.Linear):
            return _amx.AmxLinear(model.weight, model.bias).eval()
    kind = type(model).__name__
    wide = None
    if _amx.kernel() is not None:
        wide = lambda w, b, h, s: _amx.AmxLinear(w, b, h, s).eval()
    if (
        kind == "CohereAsrV2DecoderMLP"
        and path.startswith("model.decoder.")
        and _q4.fusable([model.gate_proj, model.up_proj])
    ):
        gate_up = _q4.fuse([model.gate_proj, model.up_proj], wide)
        down = fold(model.down_proj, f"{path}down_proj.")
        return _q4.FeedForward(model, gate_up, down, model.gate_proj.out_features).eval()
    if (
        kind == "CohereAsrV2EncoderFeedForward"
        and path.startswith("model.encoder.")
        and _amx.fusable([model.gate_proj, model.up_proj])
    ):
        down = fold(model.down_proj, f"{path}down_proj.")
        return _amx.FeedForward(model, model.gate_proj, model.up_proj, down).eval()
    result = fork(model)
    for name, module in model.named_children():
        setattr(result, name, fold(module, f"{path}{name}."))
    if (
        kind == "CohereAsrV2EncoderAttention"
        and path.startswith("model.encoder.")
        and _amx.fusable([model.q_proj, model.k_proj, model.v_proj])
    ):
        layers = [model.q_proj, model.k_proj, model.v_proj]
        qkv = _amx.fused(layers)
        if _amx.EncoderAttention.usable(model, qkv):
            return _amx.EncoderAttention(model, qkv, result.o_proj).eval()
        result.q_proj, result.k_proj, result.v_proj = _amx.slices(_amx.Shared(qkv), layers)
    if kind == "CohereAsrV2EncoderConvolutionModule" and path.startswith("model.encoder."):
        pw1 = getattr(result.pointwise_conv1, "proj", None)
        pw2 = getattr(result.pointwise_conv2, "proj", None)
        if _amx.Convolution.usable(model, pw1, pw2):
            return _amx.Convolution(model, pw1, pw2).eval()
    if kind == "CohereAsrV2EncoderBlock" and path.startswith("model.encoder."):
        _amx.absorb_norms(result)
        if _amx.sums_in_place(result):
            result.__class__ = _amx.summing(type(model))
    if (
        kind == "CohereAsrV2Attention"
        and path.startswith("model.decoder.")
        and _q4.fusable([model.q_proj, model.k_proj, model.v_proj])
    ):
        layers = [model.q_proj, model.k_proj, model.v_proj]
        qkv = _q4.fuse(layers, wide)
        if _q4.DecoderAttention.usable(model, qkv):
            AttentionInterface.register(DECODE_ATTENTION, _q4.attention)
            return _q4.DecoderAttention(model, qkv, result.o_proj).eval()
        result.q_proj, result.k_proj, result.v_proj = _amx.slices(_amx.Shared(qkv), layers)
    if (
        kind in ("CohereAsrV2Attention", "CohereAsrV2CrossAttention")
        and path.startswith("model.decoder.")
        and _q4.kernel() is not None
        and getattr(model.config, "_attn_implementation", None) == "sdpa"
    ):
        # Decoding steps attend with one query row per head. Only these modules see
        # the change: the decoder still builds its masks for SDPA.
        AttentionInterface.register(DECODE_ATTENTION, _q4.attention)
        result.config = copy(model.config)
        result.config._attn_implementation = DECODE_ATTENTION
        if _q4.CrossAttention.usable(result, DECODE_ATTENTION):
            return _q4.CrossAttention(result).eval()
    if kind == "CohereAsrV2EncoderSubsamplingConv2D":
        return ChannelsLastSubsampler(result).eval()
    if (
        kind == "CohereAsrV2ForConditionalGeneration"
        and isinstance(getattr(result, "proj_out", None), torch.nn.Module)
        and "logits_to_keep" not in inspect.signature(type(model).forward).parameters
    ):
        result.proj_out = LastPositions(result.proj_out)
        result.__class__ = keeps_last(type(model))
    return result


@torch.inference_mode()
def process(model, proc, xs, size=4, reuse=True, timestamps=True):
    ids = sorted(range(len(xs)), key=lambda i: len(xs[i]))
    output = [None] * len(ids)
    for start in range(0, len(ids), size):
        indices = ids[start : start + size]
        target = projected(model) if reuse else model
        result = run(target, proc, [xs[i] for i in indices], timestamps=timestamps)
        for i, row in zip(indices, result, strict=True):
            output[i] = row
    return output


def _init(model, processor, threads):
    global _model, _proc
    _model, _proc = model, processor
    torch.set_num_threads(threads)
    if _amx.kernel() is not None and not _amx.enable():
        raise RuntimeError("AMX tile state unavailable in worker")


def _batch(task):
    items, timestamps = task
    return list(
        zip(
            [i for i, _ in items],
            process(
                _model, _proc, [x for _, x in items], len(items), timestamps=timestamps
            ),
            strict=True,
        )
    )


class QueueCPU:
    def __init__(self, model, processor, workers=4, threads=1):
        if torch.get_num_threads() != 1 or torch.cuda.is_initialized():
            raise RuntimeError("Start with one torch thread and no CUDA context")
        self.pool = mp.get_context("fork").Pool(
            workers, _init, (model, processor, threads)
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.terminate() if exc[0] else self.pool.close()
        self.pool.join()

    def run(self, xs, size=4, timestamps=True):
        if size < 1:
            raise ValueError("Batch size must be positive")
        items = sorted(enumerate(xs), key=lambda pair: len(pair[1]))
        batches = [
            (items[j : j + size], timestamps) for j in range(0, len(items), size)
        ]
        output = [None] * len(items)
        for batch in self.pool.imap_unordered(_batch, reversed(batches), chunksize=1):
            for i, row in batch:
                output[i] = row
        return output
