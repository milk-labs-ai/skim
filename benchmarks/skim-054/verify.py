"""Verify the installed wheel, using complete 0.5.3 output hashes per device."""

import os, sys, time, json, hashlib, statistics, csv
from pathlib import Path

device = sys.argv[1]
if device == "cpu":
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    assert len(os.sched_getaffinity(0)) == 4
import torch
from milk_asr import SkimBatch, __version__
from unique import queue
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

words = EnglishTextNormalizer({})


def errors(ref, hyp):
    a, b = words(ref).split(), words(hyp).split()
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1):
            q.append(min(q[-1] + 1, p[j] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1], len(a)


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def main():
    assert __version__ == "0.5.4"
    expected = {
        "cpu": (
            "839b6c90b60a495b2a9f2518544b7057a2764e555e54a3b40416c74e6a9d90c4",
            "37d25041af5b7fbfc352b940a416eeaae67f54cc572e5c50d3c1f9b96a2165ae",
            69,
        ),
        "t4": (
            "c3dc572b479acb8e51e03d95ac11d66f1baf327f04e80890b533961ab97f532d",
            "f98dfc60be0681ba1fa8611d69e986143e3655e82c6202d9f62435be83db2057",
            68,
        ),
    }[device]
    torch.set_num_threads(1 if device == "cpu" else 4)
    torch.set_num_interop_threads(1)
    print(
        "DEVICE",
        device,
        torch.__version__,
        __version__,
        torch.cuda.get_device_name()
        if device == "t4"
        else next(
            s
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
    )
    with SkimBatch(
        device, model_id=str(Path("skim").resolve()), local_files_only=True
    ) as model:
        data = queue()
        xs = [x for _, x, _ in data]
        sec = sum(map(len, xs)) / 16000
        warm = xs if device == "t4" else xs[:16]
        for mode in [True, False]:
            model.transcribe(warm, timestamps=mode)
        print("WARM")
        times = {True: [], False: []}
        gold = None
        for i in range(6 if device == "t4" else 1):
            for mode in [True, False] if i in (0, 3, 4) else [False, True]:
                if device == "t4":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                rows = model.transcribe(xs, timestamps=mode)
                if device == "t4":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                times[mode].append(elapsed)
                checks = [
                    errors(t, r[0]) for (_, _, t), r in zip(data, rows, strict=True)
                ]
                edits, n = map(sum, zip(*checks))
                h = digest(rows)
                print(
                    "PASS_DATA",
                    i,
                    mode,
                    elapsed,
                    sec / elapsed,
                    edits,
                    n,
                    h,
                    flush=True,
                )
                if (edits, n, h) != (expected[2], 3800, expected[0 if mode else 1]):
                    raise RuntimeError("Parity failure")
                if gold is None:
                    gold = rows
                if rows != (gold if mode else [(t, r, []) for t, r, _ in gold]):
                    raise RuntimeError("Cross-mode difference")
        for mode, ts in times.items():
            print("RESULT", mode, statistics.median(ts), sec / statistics.median(ts))
        print("PASS", device, len(gold))


if __name__ == "__main__":
    main()
