"""Matched CPU throughput and complete output regression check."""

import os

os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
assert len(os.sched_getaffinity(0)) == 4
import time, json, csv, hashlib
from pathlib import Path
import torch
from milk_asr import Skim, __version__
from queue_cpu import QueueCPU
from fast_cpu import fold, process
from unique import queue
from evaluate import words, errors


def digest(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()


def main():
    assert __version__ == "0.5.3"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(
        torch.__version__,
        __version__,
        os.sched_getaffinity(0),
        next(
            line
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
    )
    engine = Skim(
        device="cpu", model_id=str(Path("skim").resolve()), local_files_only=True
    )
    model = fold(engine.model)
    with QueueCPU(model, engine.processor) as q:
        data = queue()
        xs = [x for _, x, _ in data]
        sec = sum(map(len, xs)) / 16000
        torch.set_num_threads(4)

        def baseline(audio):
            return process(model, engine.processor, audio)

        modes = {
            "previous": baseline,
            "queue": q.run,
            "text": lambda x: q.run(x, timestamps=False),
        }
        for f in modes.values():
            f(xs[:16])
        outputs = {}
        for name in ["queue", "previous", "text"]:
            start = time.perf_counter()
            out = modes[name](xs)
            elapsed = time.perf_counter() - start
            outputs[name] = out
            edits = sum(
                errors(words(t), words(o[0]))
                for (_, _, t), o in zip(data, out, strict=True)
            )
            print(name, elapsed, sec / elapsed, edits, digest(out), flush=True)
        with open("regression.csv", "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(
                [
                    "id",
                    "text_match",
                    "route_match",
                    "chunks_match",
                    "text_only_match",
                    "words",
                    "edits",
                ]
            )
            for (i, _, t), a, b, c in zip(
                data, *[outputs[n] for n in modes], strict=True
            ):
                w.writerow(
                    [
                        i,
                        a[0] == b[0],
                        a[1] == b[1],
                        a[2] == b[2],
                        c == (*a[:2], []),
                        len(words(t)),
                        errors(words(t), words(b[0])),
                    ]
                )
        assert (
            digest(outputs["previous"])
            == "839b6c90b60a495b2a9f2518544b7057a2764e555e54a3b40416c74e6a9d90c4"
        )
        assert outputs["previous"] == outputs["queue"]
        assert outputs["text"] == [(t, r, []) for t, r, _ in outputs["queue"]]
        print("PASS")


if __name__ == "__main__":
    main()
