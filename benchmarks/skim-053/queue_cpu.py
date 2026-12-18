"""Linux offline queue. Launch from a single-threaded CPU-only process."""

import multiprocessing as mp
import torch
from fast_cpu import process


def _init(model, processor, threads):
    global _model, _proc
    _model, _proc = model, processor
    torch.set_num_threads(threads)


def _batch(task):
    items, timestamps = task
    return list(
        zip(
            [i for i, _ in items],
            process(
                _model, _proc, [x for _, x in items], len(items), timestamps=timestamps
            ),
            strict=True,
        )
    )


class QueueCPU:
    def __init__(self, model, processor, workers=4, threads=1):
        if torch.get_num_threads() != 1 or torch.cuda.is_initialized():
            raise RuntimeError("Start with one torch thread and no CUDA context")
        self.pool = mp.get_context("fork").Pool(
            workers, _init, (model, processor, threads)
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.terminate() if exc[0] else self.pool.close()
        self.pool.join()

    def run(self, xs, size=4, timestamps=True):
        if size < 1:
            raise ValueError("Batch size must be positive")
        items = sorted(enumerate(xs), key=lambda pair: len(pair[1]))
        batches = [
            (items[j : j + size], timestamps) for j in range(0, len(items), size)
        ]
        output = [None] * len(items)
        for batch in self.pool.imap_unordered(_batch, reversed(batches), chunksize=1):
            for i, row in batch:
                output[i] = row
        return output
