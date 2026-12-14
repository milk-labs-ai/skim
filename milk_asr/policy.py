"""Reference-free P9 decoding. Each alternative starts from the same greedy Nano."""

import torch

from . import runtime as rt

THRESHOLD = -0.08
BEAMS = 4


def route(text, mean_lp):
    return not text.strip() or mean_lp <= THRESHOLD


@torch.inference_mode()
def decode(model, processor, audio, mode, beams):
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
    if indices is None:
        assert len(chunks) == len(audio)
        return list(map(rt.clean_text, chunks))
    result = [[] for _ in audio]
    for i, text in zip(
        indices.tolist() if torch.is_tensor(indices) else indices, chunks, strict=True
    ):
        result[int(i[0] if isinstance(i, (list, tuple)) else i)].append(text)
    return [rt.clean_text(" ".join(ts)) for ts in result]
