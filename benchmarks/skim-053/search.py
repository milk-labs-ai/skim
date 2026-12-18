from paired_cpu import torch, Skim, Path, fold, time
from milk_asr import __version__
from queue_cpu import QueueCPU
from corpus import load

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
assert __version__ == "0.5.3"
e = Skim(device="cpu", model_id=str(Path("skim").resolve()), local_files_only=True)
m = fold(e.model)
print("ready")
dev = load()
xs = [
    dev[i][1] for i in [53, 14, 31, 37, 26, 34, 64, 28, 22, 21, 60, 35, 18, 44, 58, 41]
]
gold = None
for w in [4, 2, 1]:
    with QueueCPU(m, e.processor, w, 4 // w) as q:
        q.run(xs[:4], 1)
        for b in [4, 2, 8] if w > 1 else [4]:
            start = time.perf_counter()
            out = q.run(xs, b)
            elapsed = time.perf_counter() - start
            if gold is None:
                gold = out
            print(w, b, elapsed, sum(map(len, xs)) / 16000 / elapsed, out == gold)
