"""Milk Labs Skim 0.5.2. English transcription with optional word timestamps."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from . import policy
from . import runtime as rt
from .assets import MODEL_ID, resolve


def read_audio(source):
    """Decode files, encoded bytes or a mono waveform supplied by an ASR client."""
    if isinstance(source, (bytes, bytearray)):
        source = BytesIO(source)
    if isinstance(source, np.ndarray):
        source = {"array": source, "sampling_rate": 16000}
    if isinstance(source, dict):
        sr = source.get("sampling_rate")
        if not isinstance(sr, (int, np.integer)) or sr <= 0:
            raise ValueError("Supply a positive integer sampling_rate")
        wav = np.asarray(source.get("array", source.get("raw")))
        if wav.ndim != 1 or wav.dtype.kind != "f":
            raise ValueError("Expected a mono floating-point waveform")
        wav = np.ascontiguousarray(wav, dtype=np.float32)
    else:
        if isinstance(source, (str, Path)) and not Path(source).is_file():
            raise FileNotFoundError(f"Audio file not found: {source}")
        try:
            wav, sr = sf.read(source, dtype="float32")
        except sf.LibsndfileError as exc:
            raise ValueError(
                "Cannot decode audio. Try a WAV or FLAC recording."
            ) from exc
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
    if not len(wav) or not np.isfinite(wav).all():
        raise ValueError("Expected nonempty, finite audio")
    if sr != 16000:
        wav = soxr.resample(wav, sr, 16000)
    if not len(wav) or not np.isfinite(wav).all():
        raise ValueError("Expected finite audio samples after resampling")
    return wav


def align(m, proc, wav, text, mode):
    encoded = rt._encode_audio(m, proc, [wav], "en", mode, alignment=True)
    return _align_encoded(m, proc, encoded, text)


def _align_encoded(m, proc, encoded, text):
    inputs, idx, enc = encoded
    if torch.is_tensor(idx):
        idx = idx.tolist()
    feat, mask = inputs["input_features"], inputs["attention_mask"]
    logits = m.get_alignment_logits(enc, feat, mask)
    if logits.word_boundary_logits is None or logits.word_timestamp_logits is None:
        raise RuntimeError("Missing timing logits")
    return proc.align_word_timestamps(
        [text], logits, mask, language="en", audio_chunk_index=idx
    )[0]


@dataclass
class Transcript:
    text: str
    words: list
    mean_logprob: float
    decoding: str


class Skim:
    """Reusable English ASR model. Skim() is equivalent to Skim.from_pretrained()."""

    @classmethod
    def from_pretrained(
        cls,
        model_id=MODEL_ID,
        *,
        device="auto",
        format="safetensors",
        cache_dir=None,
        local_files_only=False,
        low_memory=False,
    ):
        """Load the pinned Hub release or a local model directory."""
        return cls(
            device=device,
            model_id=model_id,
            format=format,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            low_memory=low_memory,
        )

    @torch.inference_mode()
    def __init__(
        self,
        device="auto",
        *,
        model_id=MODEL_ID,
        format="safetensors",
        cache_dir=None,
        local_files_only=False,
        low_memory=False,
    ):
        if device not in ("cpu", "auto", "cuda"):
            raise ValueError("Use auto, cpu or cuda")
        if device != "cpu":
            capable = torch.cuda.is_available() and torch.cuda.is_bf16_supported(
                including_emulation=False
            )
            if device == "cuda" and not capable:
                raise RuntimeError(
                    "CUDA requires a CUDA build of PyTorch and a BF16-capable GPU. Use cpu otherwise."
                )
            device = "cuda" if capable else "cpu"
        self.device = device
        base, weights = resolve(model_id, format, cache_dir, local_files_only)
        self.model, self.processor, _ = rt.load_quantized_nano(base, weights, device)
        if self.model.alignment_head is None:
            raise RuntimeError("Alignment network missing")
        # Keep decoder weights hot across tokens. Optionally unpack encoder projections on demand.
        encoder = set(self.model.get_encoder().modules()) if low_memory else set()
        for layer in self.model.modules():
            if (
                isinstance(layer, (rt.PackedQuantLinear, rt.SharedPackedTable))
                and layer not in encoder
            ):
                layer.register_buffer(
                    "_dense", layer.dequantize(layer.scales.dtype), persistent=False
                )
        self.model.generation_config.num_beams = 1
        self.model.generation_config.do_sample = False

    @torch.inference_mode()
    def transcribe(self, path, timestamps=True, mode="verbatim"):
        if mode not in ("verbatim", "clean"):
            raise ValueError("Use verbatim or clean")
        wav = read_audio(path)
        m, p = self.model, self.processor
        # Keep activations local to this request. A retry may change the
        # transcript, but alignment still uses the same acoustic frames.
        encoded = None
        if timestamps and self.device == "cpu":
            encoded = rt._encode_audio(m, p, [wav], "en", mode, alignment=True)
            g = rt._decode_greedy(m, p, encoded, 1)[0]
        else:
            g = rt.transcribe_batch(m, p, [wav], transcript_mode=mode)[0]
        text = g["text"]
        second = policy.route(text, g["mean_logprob"])
        if second:
            text = policy.decode(m, p, [wav], mode, policy.BEAMS)[0]
        words = []
        if timestamps and text.strip():
            if encoded is None:
                words = align(m, p, wav, text, mode)["chunks"]
            else:
                words = _align_encoded(m, p, encoded, text)["chunks"]
        return Transcript(
            text, words, g["mean_logprob"], "beam4" if second else "greedy"
        )
