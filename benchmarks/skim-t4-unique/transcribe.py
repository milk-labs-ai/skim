"""Offline queue of up to 256 short English audio files."""

import sys, json, torch, numpy as np, soundfile as sf, soxr
from adapter import load
from skim_fast import pipeline


def read(path):
    a, sr = sf.read(path, dtype="float32", always_2d=True)
    x = a.mean(axis=1)
    return x if sr == 16000 else soxr.resample(x, sr, 16000)


if __name__ == "__main__":
    paths = sys.argv[1:]
    if not 1 <= len(paths) <= 256:
        raise SystemExit("Pass 1 to 256 file paths")
    torch.set_num_threads(4)
    m, p = load("skim", "skim")
    for path, (text, route, words) in zip(
        paths, pipeline(m, p, [read(path) for path in paths]), strict=True
    ):
        print(
            json.dumps(
                dict(path=path, text=text, route=route, words=words), ensure_ascii=False
            )
        )
