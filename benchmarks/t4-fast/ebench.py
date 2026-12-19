"""Tune the encoder INT8 GEMM tile configs on the GPU in use: python ebench.py [cfgs] (default: all for the arch).

Records the (M, N, K, residual) of every encoder GEMM in one skim8 pass over the skim-054 queue, times each tile
config on those shapes (random int8 data, CUDA graphs), and prints the best config per (N, K) as a SKIM_ENC_CFG
string together with the per-pass GEMM time of each config.
"""
import collections, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "fast"))
import torch
import i8
from gbench import t_graph

seen = collections.Counter()
_orig = i8.gemm


def rec(a, sa, w, sw, bias, out, residual=False, cfg=None):
    if cfg is None:
        seen[(a.shape[0], w.shape[0], a.shape[1], bool(residual))] += 1
    return _orig(a, sa, w, sw, bias, out, residual, cfg)


i8.gemm = rec
from bench import MODEL, load_data
import skim8
xs = [x for _, x, _ in load_data()]
m = skim8.load(MODEL)
m.transcribe(xs, timestamps=True)
seen.clear()
m.transcribe(xs, timestamps=True)
i8.gemm = _orig
cfgs = [int(c) for c in sys.argv[1].split(",")] if len(sys.argv) > 1 else (list(range(12)) if i8.SM80 else list(range(5)))
print("GPU", torch.cuda.get_device_name(), i8.SM, "distinct shapes", len(seen), "gemms/pass", sum(seen.values()))
tot = collections.defaultdict(lambda: collections.defaultdict(float))  # (N,K) -> cfg -> us/pass
ops = collections.defaultdict(float)
for (M, N, K, res), cnt in sorted(seen.items()):
    qa = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
    qw = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
    sa = torch.rand(M, device="cuda"); sw = torch.rand(N, device="cuda")
    b = torch.zeros(N, device="cuda", dtype=torch.half)
    o = torch.zeros(M, N, device="cuda", dtype=torch.half)
    ops[(N, K)] += 2 * M * N * K * cnt
    for c in cfgs:
        try:
            t = t_graph(lambda: i8.gemm(qa, sa, qw, sw, b, o, residual=res, cfg=c), reps=10, iters=5)
        except RuntimeError:
            t = float("inf")
        tot[(N, K)][c] += t * cnt
best = {}
print("N K " + " ".join(f"c{c:>6d}" for c in cfgs) + "   (ms per pass)")
for nk, d in sorted(tot.items()):
    best[nk] = min(d, key=d.get)
    print(*nk, " ".join(f"{d[c] / 1000:7.2f}" for c in cfgs), f"best c{best[nk]} {ops[nk] / d[best[nk]] / 1e6:.1f} TOPS")
for c in cfgs:
    print(f"all c{c}: {sum(d[c] for d in tot.values()) / 1000:.1f} ms")
print(f"best mix: {sum(d[best[nk]] for nk, d in tot.items()) / 1000:.1f} ms, {sum(ops.values()) / 1e12:.2f} TOPs/pass")
print("SKIM_ENC_CFG=" + ",".join(f"{n}:{k}:{c}" for (n, k), c in sorted(best.items())))
