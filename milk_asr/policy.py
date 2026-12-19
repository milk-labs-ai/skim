"""Reference-free P9 decoding. Each alternative starts from the same greedy Nano."""

import re

import torch

from . import runtime as rt

THRESHOLD = -0.08
BEAMS = 4


def route(text, mean_lp):
    return not text.strip() or mean_lp <= THRESHOLD


@torch.inference_mode()
def decode(model, processor, audio, mode, beams, *, details=False):
    mi, indices = rt._prepare_model_inputs(
        processor,
        audio,
        next(model.parameters()).device,
        next(model.parameters()).dtype,
        language="en",
        transcript_mode=mode,
    )
    seq = model.generate(
        **mi,
        num_beams=beams,
        do_sample=False,
        max_new_tokens=448,
        max_length=None,
        length_penalty=1.0,
    )
    chunks = processor.batch_decode(seq, skip_special_tokens=True)
    if details:
        return rt.chunk_info(
            processor,
            model,
            mi,
            seq,
            indices,
            [rt.clean_text(t) for t in chunks],
            len(audio),
            448,
        )
    if indices is None:
        assert len(chunks) == len(audio)
        return list(map(rt.clean_text, chunks))
    result = [[] for _ in audio]
    for i, text in zip(
        indices.tolist() if torch.is_tensor(indices) else indices, chunks, strict=True
    ):
        result[int(i[0] if isinstance(i, (list, tuple)) else i)].append(text)
    return [rt.clean_text(" ".join(ts)) for ts in result]


def minimum_frames(processor, text):
    """CTC requires a blank between two adjacent instances of a label."""
    _, labels, repeats = processor._alignment_targets(text, "en")
    return len(labels) + repeats


def needs_beam(first):
    return route(first["text"], first["mean_logprob"]) or any(
        chunk["capped"] for chunk in first["chunks"]
    )


def collapse_loop(text):
    """Keep one copy of an exact trailing word loop, only after a real prefix."""
    words = text.split()
    start = len(words) - 1
    while start > 0 and words[start - 1] == words[-1]:
        start -= 1
    if start > 0 and len(words) - start >= 4:
        return " ".join(words[: start + 1])
    return None


def select_chunk(processor, greedy, beam):
    """Reject unfinished beams and paths too long even with doubled CTC frames."""
    frames = beam["frames"]
    if frames != greedy["frames"] or frames <= 0:
        raise ValueError("Greedy and beam audio frames must match")
    if not beam["capped"] and minimum_frames(processor, beam["text"]) <= 2 * frames:
        return beam["text"], "beam4"
    if not greedy["capped"] and 0 < minimum_frames(processor, greedy["text"]) <= frames:
        return greedy["text"], "greedy"
    # Both passes failed. Never shorten a feasible transcript. Require exact
    # agreement on every retained word, including case and punctuation.
    prefix = collapse_loop(beam["text"])
    if (
        prefix
        and prefix == collapse_loop(greedy["text"])
        and 0 < minimum_frames(processor, prefix) <= frames
    ):
        return prefix, "recovered"
    raise RuntimeError(
        "No reliable Skim transcript. Retry with a shorter segment or clearer audio."
    )


LOOP_REPEATS = 10


def finalize(text):
    """Drop ellipses and cut runaway loops of a one- to three-word phrase repeated 10+ times to one copy."""
    words = re.sub(r"\s*(\.\.\.|\u2026)\s*", " ", text).split()
    keys = [re.sub(r"[^\w']", "", w.lower()) for w in words]
    out, i = [], 0
    while i < len(words):
        for n in (1, 2, 3):
            k = 1
            while i + (k + 1) * n <= len(words) and keys[i + k * n : i + (k + 1) * n] == keys[i : i + n]:
                k += 1
            if k >= LOOP_REPEATS and all(keys[i : i + n]):
                out += words[i : i + n]
                i += k * n
                break
        else:
            out.append(words[i])
            i += 1
    return rt.clean_text(" ".join(out))


def select(processor, first, second):
    """Choose per chunk without discarding unaffected parts of long recordings."""
    text, source = _select(processor, first, second)
    return finalize(text), source


def _select(processor, first, second):
    if second is None:
        if needs_beam(first):
            raise ValueError("Missing beam results")
        return first["text"], "greedy"
    parts, sources = [], set()
    for greedy, beam in zip(first["chunks"], second, strict=True):
        text, source = select_chunk(processor, greedy, beam)
        sources.add(source)
        parts.append(text)
    selected = "mixed" if len(sources) > 1 else sources.pop()
    return rt.clean_text(" ".join(parts)), selected


def recognize(model, processor, wav, mode):
    first = rt.transcribe_batch(
        model, processor, [wav], transcript_mode=mode, details=True
    )[0]
    second = (
        decode(model, processor, [wav], mode, BEAMS, details=True)[0]
        if needs_beam(first)
        else None
    )
    text, source = select(processor, first, second)
    return text, source, first["mean_logprob"]
