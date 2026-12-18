"""Check the faster development configuration against the same frozen CPU output."""

import os

os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
assert len(os.sched_getaffinity(0)) == 4
from validate_queue import (
    torch,
    Skim,
    Path,
    fold,
    QueueCPU,
    queue,
    time,
    digest,
    words,
    errors,
    __version__,
)


def main():
    assert __version__ == "0.5.3"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    e = Skim(device="cpu", model_id=str(Path("skim").resolve()), local_files_only=True)
    model = fold(e.model)
    with QueueCPU(model, e.processor, 2, 2) as q:
        data = queue()
        xs = [x for _, x, _ in data]
        q.run(xs[:16], 8)
        start = time.perf_counter()
        out = q.run(xs, 8)
        elapsed = time.perf_counter() - start
        edits = sum(
            errors(words(t), words(r[0]))
            for (_, _, t), r in zip(data, out, strict=True)
        )
        print(
            "two_by_eight",
            elapsed,
            sum(map(len, xs)) / 16000 / elapsed,
            edits,
            digest(out),
        )
        assert (
            digest(out)
            == "839b6c90b60a495b2a9f2518544b7057a2764e555e54a3b40416c74e6a9d90c4"
        )
        print("PASS")


if __name__ == "__main__":
    main()
