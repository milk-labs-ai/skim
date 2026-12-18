"""Explicit FP16 inference on T4. Each model uses its own environment."""

import sys
from pathlib import Path
import torch


@torch.inference_mode()
def load(name, root):
    root = Path(root).resolve()
    if torch.cuda.get_device_capability() != (7, 5):
        raise RuntimeError("This adapter targets SM 7.5")
    if name == "skim":
        from milk_asr import Skim, __version__

        if __version__ != "0.5.3":
            raise RuntimeError("Use milk-asr 0.5.3")
        engine = Skim(device="cpu", model_id=str(root), local_files_only=True)
        model, proc = engine.model, engine.processor
    elif name == "one":
        sys.path.append(str(root))
        import recognize

        model, proc = recognize.load(
            root / "model.safetensors", root / "processor", device="cpu", verify=True
        )
        model = recognize.cache_weights(model)
    else:
        raise ValueError(name)
    model.half()
    model.alignment_head.float()
    for value in list(model.parameters()) + list(model.buffers()):
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError("Nonfinite FP16 weights")
    return model.cuda().eval(), proc


class Capture:
    """Request-local view. Never patch a shared model or retain other requests."""

    def __init__(self, model):
        self.model = model
        self.inputs = None

    def __getattr__(self, key):
        return getattr(self.model, key)

    def get_encoder(self):
        return self.encode

    def encode(self, input_features, attention_mask):
        cfg = self.model.config.alignment_head_config
        enc = self.model.get_encoder()(
            input_features=input_features,
            attention_mask=attention_mask,
            output_hidden_states=[
                cfg.word_timestamp_layer + 1,
                cfg.word_boundary_layer + 1,
            ],
        )
        self.inputs = enc, input_features, attention_mask
        return enc


@torch.inference_mode()
def run(name, model, proc, audio, *, reuse=True, timestamps=True):
    """One batch of English 16 kHz mono float32 arrays. One window per recording."""
    if not audio or any(x.ndim != 1 or not 1600 <= len(x) <= 560000 for x in audio):
        raise ValueError("Use 0.1 to 35 second mono recordings")
    view = Capture(model)
    target = view if reuse and timestamps else model
    if name == "skim":
        from milk_asr import runtime, policy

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
    elif name == "one":
        import mbr_decode

        rows, stats = mbr_decode.decode(target, proc, audio, keep_candidates=True)
        if stats["capped"] or any(len(r) != 1 for r in rows):
            raise RuntimeError("Unexpected capped or multi-window output")
        texts = [r[0]["original"] for r in rows]
        routes = ["mbr" if r[0]["samples"] else "greedy" for r in rows]
    else:
        raise ValueError(name)
    if not timestamps:
        return [(t, r, []) for t, r in zip(texts, routes, strict=True)]
    if not reuse:
        req = proc.apply_transcription_request(
            audio,
            language="en",
            transcript_mode="verbatim",
            processor_kwargs={"sampling_rate": 16000},
        )
        view.encode(
            req.input_features.to("cuda", torch.float16), req.attention_mask.cuda()
        )
    enc, feat, mask = view.inputs
    logits = model.get_alignment_logits(enc, feat, mask)
    aligned = proc.align_word_timestamps(texts, logits, mask, language="en")
    if any(a["alignment_error"] or a["unaligned_words"] for a in aligned):
        raise RuntimeError(
            "Incomplete word alignment. Inspect the recording or use --text-only."
        )
    return [(t, r, a["chunks"]) for t, r, a in zip(texts, routes, aligned, strict=True)]
