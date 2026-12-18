"""Run with OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1."""

import argparse
from pathlib import Path
import json
import soundfile as sf
import torch
from milk_asr import Skim, __version__
from fast_cpu import fold
from queue_cpu import QueueCPU


def main():
    parser = argparse.ArgumentParser(description="Skim offline English CPU queue")
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--text-only", action="store_true")
    args = parser.parse_args()
    if __version__ != "0.5.3":
        parser.error("Use the pinned milk-asr 0.5.3 wheel")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    engine = Skim(
        device="cpu", model_id=str(Path("skim").resolve()), local_files_only=True
    )
    with QueueCPU(fold(engine.model), engine.processor) as pool:
        audio = []
        for path in args.files:
            x, sr = sf.read(path, dtype="float32")
            if sr != 16000 or x.ndim != 1 or not 1600 <= len(x) <= 560000:
                parser.error(f"{path} must be 16 kHz mono and 0.1 to 35 seconds long")
            audio.append(x)
        for path, (text, route, chunks) in zip(
            args.files, pool.run(audio, timestamps=not args.text_only), strict=True
        ):
            print(
                json.dumps(dict(file=str(path), text=text, route=route, chunks=chunks))
            )


if __name__ == "__main__":
    main()
