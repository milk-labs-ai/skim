"""Skim T4 path for short English speech. Use one loaded model per process, serially."""

from pathlib import Path
import torch
from . import policy, runtime
from ._capture import Capture
from types import SimpleNamespace as NS


class Replay:
    def __init__(self, m, enc, prompt, cache, cap=96):
        self.m = m
        self.cap = cap
        b, width = prompt.shape
        self.width = width
        self.pos = torch.zeros(1, device="cuda", dtype=torch.long)
        self.slots = torch.arange(cap, device="cuda")
        self.xmask = enc.attention_mask.bool()[:, None, None, :].contiguous()
        self.hidden = enc.last_hidden_state.new_zeros((b, self.xmask.shape[-1], 1))
        self.tokens = torch.full((b, cap), 2, device="cuda", dtype=torch.long)
        self.total = torch.zeros(b, device="cuda")
        self.count = torch.zeros_like(self.total)
        self.active = torch.ones_like(self.total, dtype=torch.bool)
        self.is_updated = {i: True for i in range(len(m.model.decoder.layers))}

        self.kv = []
        self.cross_attention_cache = NS(layers=[])
        for layer, cross in zip(
            cache.self_attention_cache.layers, cache.cross_attention_cache.layers
        ):
            self.kv.append(
                [
                    x.new_zeros((*x.shape[:2], cap, x.shape[-1]))
                    for x in (layer.keys, layer.values)
                ]
            )
            self.cross_attention_cache.layers.append(
                NS(
                    keys=torch.zeros_like(cross.keys),
                    values=torch.zeros_like(cross.values),
                )
            )
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph):
            self.step()

    @property
    def self_attention_cache(self):
        return self

    def update(self, k, v, i, **kw):
        a, b = self.kv[i]
        a.index_copy_(2, self.pos, k)
        b.index_copy_(2, self.pos, v)
        return a, b

    def accept(self, z):
        z = z.float()
        choice = z.argmax(-1)
        token = torch.where(self.active, choice, 2)
        self.tokens.index_copy_(1, self.pos, token[:, None])
        lp = z.log_softmax(-1).gather(1, token[:, None]).squeeze(1)
        take = self.active & (token != 2)
        self.total.add_(torch.where(take, lp, 0.0))
        self.count.add_(take.float())
        self.active.logical_and_(token != 3)

    def step(self):
        d = self.m.model.decoder
        x = d.embed_tokens(self.tokens.index_select(1, self.pos))
        pos = self.pos[None, :]
        rope = d.rotary_emb(x, position_ids=pos)
        mask = (self.slots <= self.pos)[None, None, None, :]
        for layer in d.layers:
            x = layer(
                x,
                mask,
                self.hidden,
                encoder_attention_mask=self.xmask,
                position_ids=pos,
                cache=self,
                use_cache=True,
                position_embeddings=rope,
            )
        self.pos.add_(1)
        self.accept(self.m.proj_out(d.norm(x))[:, 0])

    def decode(self, enc, prompt, cache, z):
        w = self.width
        self.xmask.copy_(enc.attention_mask[:, None, None, :])
        self.tokens.fill_(2)
        self.tokens[:, :w].copy_(prompt)
        self.active.fill_(True)
        self.total.zero_()
        self.count.zero_()
        self.pos.fill_(w)
        for (k, v), src, dst, cross in zip(
            self.kv,
            cache.self_attention_cache.layers,
            self.cross_attention_cache.layers,
            cache.cross_attention_cache.layers,
        ):
            k[:, :, :w].copy_(src.keys)
            v[:, :, :w].copy_(src.values)
            dst.keys.copy_(cross.keys)
            dst.values.copy_(cross.values)
        self.accept(z)
        for j in range(w + 1, self.cap):
            self.graph.replay()
            if (j - w) % 4 == 0 and not self.active.any().item():
                break
        if self.active.any().item():
            return None
        return self.tokens[:, : j + 1].cpu(), (
            self.total / self.count.clamp(min=1)
        ).tolist()


import numpy as np, ctypes as ct

from functools import lru_cache
import tempfile
import subprocess


@lru_cache(maxsize=1)
def _placement():
    # Build only the bundled source in a private directory, once per process.
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "place.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("place.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        place = ct.CDLL(str(lib)).place
    place.argtypes = [
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_double,
    ]
    place.restype = ct.c_int

    return place


def timewords(p, ws, spans, frames, scores):
    items = []
    anchors = []
    idx = 0
    for w, ls in ws:
        if ls:
            items.append(w)
            anchors.extend([spans[idx][0], min(frames, spans[idx + len(ls) - 1][1])])
            idx += len(ls)
    anchors = np.array(anchors, dtype=np.int32)
    out = np.empty_like(anchors)
    s = np.ascontiguousarray(
        np.concatenate([scores[:frames], scores[frames - 1 : frames]]), dtype=np.float64
    )
    assert s.shape == (frames + 1, 2) and frames > 0
    if not _placement()(
        len(s),
        len(anchors),
        s.ctypes.data,
        anchors.ctypes.data,
        out.ctypes.data,
        p.word_boundary_window_frames,
        p.word_boundary_min_duration_frames,
        p.word_boundary_penalty,
    ):
        raise ValueError("Infeasible boundaries")
    hop = p.feature_extractor.hop_length / p.feature_extractor.sampling_rate
    return [
        (w, l * hop, h * hop) for w, (l, h) in zip(items, out.reshape(-1, 2).tolist())
    ], None


import torchaudio


def narrow(p, texts, logits, mask):
    targets = [p._alignment_targets(t, "en") for t in texts]
    blank = p.alignment_tokenizer.convert_tokens_to_ids(p.word_start_token)
    ids = sorted(set(i for _, lab, _ in targets for i in lab) | {blank})
    index = {v: i for i, v in enumerate(ids)}
    # Normalize across the full vocabulary before selecting any columns.
    scores = (
        logits.word_timestamp_logits.float()
        .log_softmax(-1)
        .index_select(-1, torch.tensor(ids, device="cuda"))
        .cpu()
    )
    mask = mask.cpu()
    boundary = (
        torch.nn.functional.logsigmoid(logits.word_boundary_logits.float())
        .cpu()
        .numpy()
    )
    aligned = []
    for row, (ws, lab, repeats) in enumerate(targets):
        n = -(-int(mask[row].sum()) // p.subsampling_factor)
        if not lab or len(lab) + repeats > 2 * n:
            return p.align_word_timestamps(texts, logits, mask, language="en")
        split = 1 if len(lab) + repeats <= n else 2
        score = scores[row, :n]
        if split == 2:
            score = score.repeat_interleave(2, dim=0)
        path, _ = torchaudio.functional.forced_align(
            score[None], torch.tensor([[index[i] for i in lab]]), blank=index[blank]
        )
        step = p.subsampling_factor // split
        spans = []
        prev = None
        for j, tok in enumerate(path[0].tolist()):
            if tok != index[blank]:
                start = spans.pop()[0] if tok == prev else step * j
                spans.append((start, step * (j + 1)))
            prev = tok
        timed, err = timewords(p, ws, spans, int(mask[row].sum()), boundary[row])
        aligned.append((timed, [], err))
    return p._audio_outputs(texts, ["en"] * len(texts), aligned, mask, None)


def frontend(p, xs, fixed_prompt):
    f = p.feature_extractor
    lengths = torch.tensor([len(x) for x in xs])
    raw = torch.nn.utils.rnn.pad_sequence(
        [torch.from_numpy(x) for x in xs], batch_first=True
    )
    raw = f._apply_dither(raw, lengths).cuda()
    lengths = lengths.cuda()
    mask = torch.arange(raw.shape[1], device="cuda")[None, :] < lengths[:, None]
    raw = torch.cat(
        (raw[:, :1], raw[:, 1:] - f.preemphasis * raw[:, :-1]), 1
    ).masked_fill_(~mask, 0)
    x = f._torch_extract_fbank_features(raw, "cuda")
    frames = lengths // f.hop_length
    mask = torch.arange(x.shape[1], device="cuda")[None, :] < frames[:, None]
    valid = x * mask[:, :, None]
    mean = (valid.sum(1) / frames[:, None])[:, None]
    sd = (
        ((valid - mean).square() * mask[:, :, None]).sum(1) / (frames - 1)[:, None]
    ).sqrt()[:, None]
    x = ((x - mean) / (sd + 1e-5)) * mask[:, :, None]
    return dict(
        input_features=x.half(),
        attention_mask=mask,
        decoder_input_ids=fixed_prompt.repeat(len(xs), 1),
    ), None


def gpu_greedy(m, p, xs, view, graphs, fixed_prompt):
    mi, idx = frontend(p, xs, fixed_prompt)
    enc = view.encode(mi["input_features"], mi["attention_mask"])
    prompt = mi["decoder_input_ids"]
    assert prompt[:, 0].eq(m.config.decoder_start_token_id).all()
    pref = m.model(encoder_outputs=enc, decoder_input_ids=prompt, use_cache=True)
    z = m.proj_out(pref.last_hidden_state)[:, -1]
    key = (tuple(prompt.shape), enc.last_hidden_state.shape[1])
    if key not in graphs:
        if len(graphs) >= 12:
            graphs.pop(next(iter(graphs)))
        graphs[key] = Replay(m, enc, prompt, pref.cache)
    out = graphs[key].decode(enc, prompt, pref.cache, z)
    if out is None:
        return runtime.transcribe_batch(view, p, xs, details=True)
    seq, lp = out
    texts = [
        runtime.clean_text(t) for t in p.batch_decode(seq, skip_special_tokens=True)
    ]
    chunks = runtime.chunk_info(p, m, mi, seq, idx, texts, len(xs), 448)
    return [
        dict(text=t, mean_logprob=l, chunks=c)
        for t, l, c in zip(texts, lp, chunks, strict=True)
    ]


def rebeam(m, p, retries, fixed_prompt):
    if not retries:
        return {}
    positions, hidden, masks = zip(*retries)
    pad = torch.nn.utils.rnn.pad_sequence
    from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import (
        CohereAsrV2EncoderModelOutput,
    )

    mask = pad(masks, batch_first=True)
    states = pad(hidden, batch_first=True)
    lens = mask.sum(-1)
    frame_mask = (
        torch.arange(states.shape[1], device="cuda")[None, :]
        < ((lens + 7) // 8)[:, None]
    )
    enc = CohereAsrV2EncoderModelOutput(
        last_hidden_state=states, attention_mask=frame_mask.int()
    )
    prompt = fixed_prompt.repeat(len(positions), 1)
    seq = m.generate(
        encoder_outputs=enc,
        attention_mask=mask,
        decoder_input_ids=prompt,
        num_beams=policy.BEAMS,
        do_sample=False,
        max_new_tokens=448,
        max_length=None,
        length_penalty=1.0,
    )
    texts = [
        runtime.clean_text(t) for t in p.batch_decode(seq, skip_special_tokens=True)
    ]
    chunks = runtime.chunk_info(
        p,
        m,
        dict(attention_mask=mask, decoder_input_ids=prompt),
        seq,
        None,
        texts,
        len(texts),
        448,
    )
    return dict(zip(positions, chunks, strict=True))


@torch.inference_mode()
def pipeline(model, processor, wavs, graphs, size=64, *, timestamps=True):
    """One offline queue. Arrays must be finite mono float32 at 16 kHz."""
    if not 1 <= len(wavs) <= 256 or size != 64:
        raise ValueError("Use 1 to 256 recordings with microbatch 64")
    if any(
        x.ndim != 1
        or x.dtype != np.float32
        or not 1600 <= len(x) <= 176000
        or not np.isfinite(x).all()
        for x in wavs
    ):
        raise ValueError("Expected 0.1 to 11 seconds per clip")
    if "prompt" not in graphs:
        graphs["prompt"] = runtime._prepare_model_inputs(
            processor,
            [np.zeros(16000, dtype=np.float32)],
            torch.device("cuda"),
            torch.float16,
        )[0]["decoder_input_ids"]
    fixed_prompt = graphs["prompt"]
    graphs = graphs.setdefault("replay", {})
    order = sorted(range(len(wavs)), key=lambda i: len(wavs[i]))
    pending = []
    retry = []
    result = [None] * len(wavs)
    for j in range(0, len(order), size):
        idx = order[j : j + size]
        xs = [wavs[i] for i in idx]
        view = Capture(model) if timestamps else TextView(model)
        first = gpu_greedy(model, processor, xs, view, graphs, fixed_prompt)
        enc, feat, mask = view.inputs
        for k, r in enumerate(first):
            if policy.needs_beam(r):
                retry.append((idx[k], enc.last_hidden_state[k], mask[k]))
        pending.append((idx, first, enc, feat, mask))
    beams = rebeam(model, processor, retry, fixed_prompt)
    for idx, first, enc, feat, mask in pending:
        selected = [
            policy.select(processor, r, beams.get(i)) for i, r in zip(idx, first)
        ]
        if not timestamps:
            for i, (t, r) in zip(idx, selected, strict=True):
                result[i] = t, r, []
            continue
        logits = model.get_alignment_logits(enc, feat, mask)
        aligned = narrow(processor, [t for t, _ in selected], logits, mask)
        for i, (t, r), a in zip(idx, selected, aligned, strict=True):
            if a["alignment_error"] or a["unaligned_words"]:
                raise ValueError("alignment")
            result[i] = t, r, a["chunks"]
    return result


class TextView(Capture):
    """Keep the last encoder state needed by beam retries, omitting timestamp layers."""

    def encode(self, input_features, attention_mask):
        enc = self.model.get_encoder()(
            input_features=input_features, attention_mask=attention_mask
        )
        self.inputs = enc, input_features, attention_mask
        return enc
