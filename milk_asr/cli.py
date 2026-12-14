"""Run a batch of local recordings using one model."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

from . import MODEL_ID, Skim, __version__


def main():
    p = argparse.ArgumentParser(description="Skim English speech recognition")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("files", nargs="*", help="local WAV or FLAC files")
    p.add_argument(
        "--demo", action="store_true", help="transcribe a bundled synthetic recording"
    )

    p.add_argument(
        "--model", default=MODEL_ID, help="Skim model ID or local release directory"
    )
    p.add_argument("--cache-dir")
    p.add_argument("--offline", action="store_true")
    p.add_argument(
        "--format", choices=["safetensors", "compact"], default="safetensors"
    )
    p.add_argument("--low-memory", action="store_true")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--mode", choices=["clean", "verbatim"], default="verbatim")
    p.add_argument("--text-only", action="store_true")
    args = p.parse_args()
    if args.demo:
        args.files.insert(0, str(Path(__file__).with_name("example.flac")))
    if not args.files:
        p.error("Pass an audio file or use --demo for a built-in example.")
    for path in args.files:
        if not Path(path).is_file():
            p.error(f"Audio file not found: {path}. Use --demo to try Skim.")
    try:
        run(args)
    except LocalEntryNotFoundError:
        p.error(
            "Model files unavailable. Connect to the internet and run milk-asr --demo without --offline using the same format and cache."
        )
    except (OSError, ValueError, RuntimeError, HfHubHTTPError) as exc:
        p.error(str(exc))


def run(args):
    torch.set_num_threads(2)
    model = Skim.from_pretrained(
        args.model,
        device=args.device,
        cache_dir=args.cache_dir,
        format=args.format,
        local_files_only=args.offline,
        low_memory=args.low_memory,
    )
    for path in args.files:
        result = model.transcribe(path, mode=args.mode, timestamps=not args.text_only)
        print(
            json.dumps(
                dict(
                    path="example.flac"
                    if args.demo and path == args.files[0]
                    else path,
                    model=MODEL_ID,
                    **asdict(result),
                ),
                allow_nan=False,
                ensure_ascii=False,
            ),
            flush=True,
        )
