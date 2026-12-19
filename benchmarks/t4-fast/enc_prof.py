"""Profile the fast encoder on the benchmark buckets: python enc_prof.py [static]"""
import sys, time
sys.path.insert(0, "/tmp/w"); sys.path.insert(0, "/tmp/w/fast")
import numpy as np, torch
from bench import load_data
import skimfast as sf
xs = [x for _, x, _ in load_data()]
m = sf.load("/tmp/w/model")
order = sorted(range(len(xs)), key=lambda i: len(xs[i]))
ins = []
with torch.inference_mode():
    for s in range(0, len(xs), 64):
        b = [xs[i] for i in order[s:s + 64]]
        lc = [len(x) for x in b]
        raw = torch.zeros(len(b), max(lc))
        for j, x in enumerate(b):
            raw[j, :len(x)] = torch.from_numpy(x)
        f, fm = m.front(raw.cuda(), torch.tensor(lc).cuda(), lc)
        ins.append((f, fm))
        print("bucket", f.shape, int(fm.sum()))
    for _ in range(2):
        for f, fm in ins:
            m.enc(f, fm)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for f, fm in ins:
        m.enc(f, fm)
    torch.cuda.synchronize()
    print("encoder ms", (time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    for f, fm in ins:
        m.enc.subsample(f, fm)
    torch.cuda.synchronize()
    print("subsample ms", (time.perf_counter() - t0) * 1000)
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for f, fm in ins:
            m.enc(f, fm)
        torch.cuda.synchronize()
    print(p.key_averages().table(sort_by="cuda_time_total", row_limit=30, max_name_column_width=90))
