"""R2a loader adapted for Skim. Adapted for Milk ASR SafeTensors and compact checkpoints."""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn
from transformers import AutoConfig, AutoModelForSpeechSeq2Seq, AutoProcessor


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def maybe_pad_short(wav: np.ndarray, min_samples: int = 1600) -> np.ndarray:
    if len(wav) < min_samples:
        return np.pad(wav, (0, min_samples - len(wav)), mode="constant")
    return wav


@lru_cache(maxsize=12)
def _hadamard_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(n)).to(dtype=dtype)


def _apply_block_hadamard(x: torch.Tensor, block: int) -> torch.Tensor:
    if block <= 1 or x.shape[-1] % block != 0:
        return x
    h = _hadamard_matrix(block, x.device, x.dtype)
    orig = x.shape
    return (x.reshape(-1, block) @ h).reshape(orig)


def _unpack_nbit(qpacked: torch.Tensor, bits: int, num_elems: int) -> torch.Tensor:
    if bits == 8:
        return qpacked.reshape(-1)[:num_elems].to(torch.int16)
    if bits == 4:
        lo = (qpacked & 0x0F).to(torch.int16)
        hi = ((qpacked >> 4) & 0x0F).to(torch.int16)
        return torch.stack([lo, hi], dim=-1).reshape(-1)[:num_elems]
    raise ValueError(f"Unsupported bits={bits}")


class PackedQuantLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: int,
        group_size: int,
        sym: bool,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        inv_scale: torch.Tensor | None = None,
        hadamard_block: int = 0,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size
        self.sym = sym
        self.hadamard_block = hadamard_block
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales)
        self.zeros = None
        if zeros is not None:
            self.register_buffer("zeros", zeros)
        self.inv_scale = None
        if inv_scale is not None:
            self.register_buffer("inv_scale", inv_scale)
        self.bias = (
            nn.Parameter(bias.detach().clone(), requires_grad=False)
            if bias is not None
            else None
        )

    def dequantize(self, dtype: torch.dtype) -> torch.Tensor:
        if hasattr(self, "_dense"):
            return self._dense.to(dtype)
        q = _unpack_nbit(self.qweight, self.bits, self.out_features * self.in_features)
        q = q.reshape(self.out_features, self.in_features).to(dtype)
        g = self.group_size
        pad = (g - (self.in_features % g)) % g
        if pad:
            q = F.pad(q, (0, pad))
        q = q.reshape(self.out_features, -1, g)
        sc = self.scales.to(dtype).unsqueeze(-1)
        if self.sym:
            half = float(1 << (self.bits - 1))
            w = (q - half) * sc
        else:
            w = (q - self.zeros.to(dtype).unsqueeze(-1)) * sc
        return w.reshape(self.out_features, -1)[:, : self.in_features]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.inv_scale is not None:
            x = x * self.inv_scale.to(x.dtype)
        if self.hadamard_block > 1:
            x = _apply_block_hadamard(x, self.hadamard_block)
        w = self.dequantize(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class PackedQuantPointwiseConv1d(nn.Module):
    def __init__(self, proj: PackedQuantLinear):
        super().__init__()
        self.proj = proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.transpose(1, 2)).transpose(1, 2)


class SharedPackedTable(nn.Module):
    """Holds shared quantized embedding/LM-head buffers under `.shared.{qweight,scales}`."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bits: int,
        group_size: int,
        qweight: torch.Tensor,
        scales: torch.Tensor,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.bits = bits
        self.group_size = group_size
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales)

    def dequantize(self, dtype: torch.dtype) -> torch.Tensor:
        if hasattr(self, "_dense"):
            return self._dense.to(dtype)
        if self.bits == 8:
            return (
                self.qweight.to(dtype) * self.scales.to(dtype).unsqueeze(-1)
            ).reshape(self.num_embeddings, self.embedding_dim)
        q = _unpack_nbit(
            self.qweight, self.bits, self.num_embeddings * self.embedding_dim
        )
        q = q.reshape(self.num_embeddings, self.embedding_dim).to(dtype)
        g = self.group_size
        half = float(1 << (self.bits - 1))
        w = (q.reshape(self.num_embeddings, -1, g) - half) * self.scales.to(
            dtype
        ).unsqueeze(-1)
        return w.reshape(self.num_embeddings, self.embedding_dim)


class PackedQuantEmbedding(nn.Module):
    def __init__(self, shared: SharedPackedTable):
        super().__init__()
        self.shared = shared

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids, self.shared.dequantize(self.shared.scales.dtype))


class PackedQuantTiedLMHead(nn.Module):
    def __init__(self, shared: SharedPackedTable, bias: torch.Tensor | None = None):
        super().__init__()
        self.shared = shared
        self.bias = (
            nn.Parameter(bias.detach().clone(), requires_grad=False)
            if bias is not None
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.shared.dequantize(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def _set_submodule(root: nn.Module, path: str, mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], mod)


def load_quantized_nano(
    model_dir: str | Path, weights: Path, device: str | None = None
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Load R2a_Had128_GPTQ_W4_Emb4 strictly from local files (zero BF16 download)."""
    model_dir = Path(model_dir)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    qcfg = json.loads((model_dir / "quant_config.json").read_text())
    config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSpeechSeq2Seq.from_config(config)
    if weights.suffix == ".safetensors":
        sd = load_file(str(weights), device="cpu")
    else:
        sd = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)

    bits = int(qcfg["default_bits"])
    group_size = int(qcfg["group_size"])
    sym = bool(qcfg["sym"])
    had_block = int(qcfg["hadamard_block"])

    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and f"{name}.qweight" in sd:
            qw, sc = sd[f"{name}.qweight"], sd[f"{name}.scales"]
            lin = PackedQuantLinear(
                mod.in_features,
                mod.out_features,
                bits,
                group_size,
                sym,
                torch.empty_like(qw),
                torch.empty_like(sc),
                torch.empty_like(sd[f"{name}.zeros"])
                if f"{name}.zeros" in sd
                else None,
                mod.bias,
                torch.empty_like(sd[f"{name}.inv_scale"])
                if f"{name}.inv_scale" in sd
                else None,
                had_block,
            )
            _set_submodule(model, name, lin)
        elif isinstance(mod, nn.Conv1d) and f"{name}.proj.qweight" in sd:
            qw, sc = sd[f"{name}.proj.qweight"], sd[f"{name}.proj.scales"]
            lin = PackedQuantLinear(
                mod.in_channels,
                mod.out_channels,
                bits,
                group_size,
                sym,
                torch.empty_like(qw),
                torch.empty_like(sc),
                torch.empty_like(sd[f"{name}.proj.zeros"])
                if f"{name}.proj.zeros" in sd
                else None,
                mod.bias,
                torch.empty_like(sd[f"{name}.proj.inv_scale"])
                if f"{name}.proj.inv_scale" in sd
                else None,
                had_block,
            )
            _set_submodule(model, name, PackedQuantPointwiseConv1d(lin))

    emb_bits = int(qcfg.get("embed_bits", 0))
    if emb_bits in (4, 8):
        emb_q_keys = [k for k in sd if k.endswith("embed_tokens.shared.qweight")]
        emb_key = emb_q_keys[0].rsplit(".shared.qweight", 1)[0]
        old_emb = model.get_input_embeddings()
        shared = SharedPackedTable(
            old_emb.num_embeddings,
            old_emb.embedding_dim,
            emb_bits,
            128,
            torch.empty_like(sd[f"{emb_key}.shared.qweight"]),
            torch.empty_like(sd[f"{emb_key}.shared.scales"]),
        )
        _set_submodule(model, emb_key, PackedQuantEmbedding(shared))
        if hasattr(model, "proj_out"):
            _set_submodule(
                model,
                "proj_out",
                PackedQuantTiedLMHead(shared, getattr(model.proj_out, "bias", None)),
            )

    missing, unexpected = model.load_state_dict(sd, strict=False)
    allowed_tied = {"proj_out.shared.qweight", "proj_out.shared.scales"}
    assert not unexpected, f"Unexpected keys in state_dict: {unexpected}"
    assert set(missing).issubset(allowed_tied), f"Unexpected missing keys: {missing}"
    if hasattr(model, "proj_out") and hasattr(model.proj_out, "shared"):
        assert model.proj_out.shared is model.get_input_embeddings().shared, (
            "Tied embedding weight is not shared!"
        )
    model.to(device=device, dtype=dtype).eval()
    return model, processor, qcfg


def compute_greedy_confidence(
    sequences: torch.Tensor,
    scores: tuple[torch.Tensor, ...],
    prompt_len: int,
    eos_token_id: int | None,
    pad_token_id: int | None,
) -> tuple[list[float], list[float]]:
    """Compute per-item mean token log-prob and mean token entropy over generated tokens."""
    if isinstance(eos_token_id, list):
        eos_token_id = eos_token_id[0]
    bsz = sequences.shape[0]
    n_steps = len(scores)
    gen_tokens = sequences[:, prompt_len : prompt_len + n_steps]

    logp_sum = torch.zeros(bsz, device=sequences.device, dtype=torch.float32)
    ent_sum = torch.zeros(bsz, device=sequences.device, dtype=torch.float32)
    counts = torch.zeros(bsz, device=sequences.device, dtype=torch.float32)
    active = torch.ones(bsz, device=sequences.device, dtype=torch.bool)

    for t in range(n_steps):
        if not active.any():
            break
        logits = scores[t].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        toks = gen_tokens[:, t]
        tok_logp = log_probs.gather(1, toks.unsqueeze(1)).squeeze(1)
        ent = -(probs * log_probs).sum(dim=-1)

        is_pad = (
            (toks == pad_token_id)
            if pad_token_id is not None
            else torch.zeros_like(active)
        )
        mask = active & (~is_pad)
        logp_sum += torch.where(mask, tok_logp, torch.zeros_like(tok_logp))
        ent_sum += torch.where(mask, ent, torch.zeros_like(ent))
        counts += mask.float()

        if eos_token_id is not None:
            active = active & (toks != eos_token_id)

    counts = counts.clamp(min=1.0)
    mean_logp = (logp_sum / counts).cpu().tolist()
    mean_ent = (ent_sum / counts).cpu().tolist()
    return mean_logp, mean_ent


def _prepare_model_inputs(
    processor: Any,
    wavs: list[np.ndarray],
    device: torch.device,
    dtype: torch.dtype,
    language: str = "en",
    transcript_mode: str = "verbatim",
) -> tuple[dict[str, torch.Tensor], Any]:
    padded = [maybe_pad_short(w) for w in wavs]
    inputs = processor.apply_transcription_request(
        padded,
        language=language,
        processor_kwargs={"sampling_rate": 16000},
        transcript_mode=transcript_mode,
    )
    audio_chunk_index = inputs.get("audio_chunk_index")
    model_inputs: dict[str, torch.Tensor] = {}
    for k, v in inputs.items():
        if k == "audio_chunk_index" or not isinstance(v, torch.Tensor):
            continue
        if v.is_floating_point():
            model_inputs[k] = v.to(device=device, dtype=dtype)
        else:
            model_inputs[k] = v.to(device=device)
    return model_inputs, audio_chunk_index


def chunk_info(processor, model, inputs, sequences, indices, texts, n, limit):
    """Return per-chunk facts, excluding the decoder prompt and padded frames."""
    prompt = inputs["decoder_input_ids"].shape[1]
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = model.config.eos_token_id
    ends = set(eos if isinstance(eos, (list, tuple)) else [eos])
    ids = sequences[:, prompt:].tolist()
    lengths = inputs["attention_mask"].sum(-1).tolist()
    if indices is None:
        indices = range(n)
    elif torch.is_tensor(indices):
        indices = indices.tolist()
    grouped = [[] for _ in range(n)]
    for row, text, tokens, length in zip(indices, texts, ids, lengths, strict=True):
        index = int(row[0] if isinstance(row, (list, tuple)) else row)
        frames = -(-int(length) // processor.subsampling_factor)
        capped = len(tokens) >= limit and ends.isdisjoint(tokens[:limit])
        grouped[index].append(dict(text=text, frames=frames, capped=capped))
    if not all(grouped):
        raise RuntimeError("Missing recognition chunk")
    return grouped


@torch.inference_mode()
def transcribe_batch(
    model: nn.Module,
    processor: Any,
    wavs: list[np.ndarray],
    language: str = "en",
    transcript_mode: str = "verbatim",
    max_new_tokens: int = 448,
    *,
    details: bool = False,
) -> list[dict[str, Any]]:
    """Return first-pass text and confidence for each recording."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    eos_id = getattr(model.config, "eos_token_id", None)
    pad_id = getattr(model.config, "pad_token_id", None)

    mi, audio_chunk_index = _prepare_model_inputs(
        processor,
        wavs,
        device=device,
        dtype=dtype,
        language=language,
        transcript_mode=transcript_mode,
    )
    prompt_len = mi["decoder_input_ids"].shape[1]

    enc_out = model.get_encoder()(
        input_features=mi["input_features"],
        attention_mask=mi.get("attention_mask"),
    )
    out_g = model.generate(
        encoder_outputs=enc_out,
        attention_mask=mi.get("attention_mask"),
        decoder_input_ids=mi.get("decoder_input_ids"),
        max_new_tokens=max_new_tokens,
        max_length=None,
        return_dict_in_generate=True,
        output_scores=True,
    )
    mean_lp, _ = compute_greedy_confidence(
        out_g.sequences, out_g.scores, prompt_len, eos_id, pad_id
    )
    greedy_chunks = [
        clean_text(t)
        for t in processor.batch_decode(out_g.sequences, skip_special_tokens=True)
    ]
    if details:
        chunks = chunk_info(
            processor,
            model,
            mi,
            out_g.sequences,
            audio_chunk_index,
            greedy_chunks,
            len(wavs),
            max_new_tokens,
        )
    if audio_chunk_index is None:
        return [
            {
                "text": t,
                "mean_logprob": float(lp),
                **({"chunks": chunks[i]} if details else {}),
            }
            for i, (t, lp) in enumerate(zip(greedy_chunks, mean_lp, strict=True))
        ]
    indices = (
        audio_chunk_index.tolist()
        if torch.is_tensor(audio_chunk_index)
        else audio_chunk_index
    )
    texts = [[] for _ in wavs]
    scores = [[] for _ in wavs]
    for idx, text, lp in zip(indices, greedy_chunks, mean_lp, strict=True):
        i = int(idx[0] if isinstance(idx, (list, tuple)) else idx)
        texts[i].append(text)
        scores[i].append(float(lp))
    return [
        {
            "text": clean_text(" ".join(ts)),
            "mean_logprob": float(np.mean(ls)) if ls else 0.0,
            **({"chunks": chunks[i]} if details else {}),
        }
        for i, (ts, ls) in enumerate(zip(texts, scores, strict=True))
    ]
