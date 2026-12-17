"""Run from a checkout with python -m benchmarks.encoder_reuse [audio ...]."""

import argparse
import csv
from dataclasses import replace
from importlib.resources import files
from statistics import median
import sys
from time import perf_counter

import torch

from milk_asr import MODEL_ID, Skim
from milk_asr.model import align, read_audio


@torch.inference_mode()
def separate(engine, wav):
    """Reconstruct the two-pass baseline with the same decoder and weights."""
    result = engine.transcribe(wav, timestamps=False)
    if not result.text.strip():
        return result
    words = align(engine.model, engine.processor, wav, result.text, "verbatim")["chunks"]
    return replace(result, words=words)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", nargs="*", default=[str(files("milk_asr") / "example.flac")])
    parser.add_argument("--model", default=MODEL_ID, help="Hub ID or local Skim directory")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=6)
    args = parser.parse_args()
    if args.threads < 1 or args.pairs < 2 or args.pairs % 2:
        parser.error("Use positive threads and a positive even number of pairs.")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    engine = Skim(device="cpu", model_id=args.model)
    writer = csv.writer(sys.stdout)
    writer.writerow(["clip", "route", "words", "pairs", "separate_ms", "reuse_ms", "speedup"])
    for path in args.audio:
        wav = read_audio(path)
        reference = separate(engine, wav)
        if engine.transcribe(wav) != reference:
            raise RuntimeError(f"Warmup mismatch for {path}")
        methods = [lambda: separate(engine, wav), lambda: engine.transcribe(wav)]
        times = [[], []]
        for i in range(args.pairs):
            for j in (i % 2, 1 - i % 2):
                start = perf_counter()
                result = methods[j]()
                times[j].append((perf_counter() - start) * 1000)
                if result != reference:
                    raise RuntimeError(f"Output mismatch for {path}, pair {i + 1}")
        a, b = map(median, times)
        writer.writerow([path, reference.decoding, len(reference.words), args.pairs, a, b, a / b])


if __name__ == "__main__":
    main()
