"""python phase2.py MODULE [passes]: per-phase times of a fast module (SKIM_PROFILE=1 adds syncs)."""
import os, sys, time
os.environ["SKIM_PROFILE"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "fast"))
import torch
torch.set_num_threads(3)
from bench import MODEL, load_data
mod = __import__(sys.argv[1])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
xs = [x for _, x, _ in load_data()]
m = mod.load(MODEL)
for ts in (True, False):
    m.transcribe(xs, timestamps=ts)
mod.TIMES.clear()
t0 = time.perf_counter()
for _ in range(n):
    m.transcribe(xs, timestamps=True)
torch.cuda.synchronize()
print("total ms/pass", (time.perf_counter() - t0) / n * 1000)
for k, v in mod.TIMES.items():
    print(f"{k:12s} {v / n * 1000:8.1f} ms")
