"""CLI for short English recordings. See README.md for limits and validation."""

import argparse
import json
import numpy as np
import soundfile as sf
import soxr
from adapter import load, run


def read(path):
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    wav = samples.mean(axis=1)
    if rate != 16000:
        wav = soxr.resample(wav, rate, 16000)
    if not np.isfinite(wav).all() or not 1600 <= len(wav) <= 560000:
        raise ValueError(f"Expected 0.1–35 seconds of finite audio in {path}")
    return wav


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["skim", "one"])
    parser.add_argument("audio", nargs="+")
    parser.add_argument(
        "--batch-size", type=int, choices=[1, 2, 4, 8, 16, 32], default=1
    )
    parser.add_argument(
        "--separate", action="store_true", help="Repeat encoding for alignment"
    )
    parser.add_argument("--text-only", action="store_true")
    args = parser.parse_args()
    model, proc = load(args.name, args.name)
    for start in range(0, len(args.audio), args.batch_size):
        paths = args.audio[start : start + args.batch_size]
        out = run(
            args.name,
            model,
            proc,
            [read(path) for path in paths],
            reuse=not args.separate,
            timestamps=not args.text_only,
        )
        for path, (text, route, words) in zip(paths, out, strict=True):
            print(
                json.dumps(
                    dict(path=path, text=text, route=route, words=words),
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )


if __name__ == "__main__":
    main()
