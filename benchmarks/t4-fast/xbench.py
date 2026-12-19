"""Decoder cross-attention kernel variants (block size, warps) on benchmark-like clip lengths."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fast"))
import torch
import kern

torch.manual_seed(0)
lens = torch.randint(23, 135, (256,), dtype=torch.int32)
N = int(lens.sum())
off = torch.cat([torch.zeros(1, dtype=torch.int32), lens.cumsum(0)[:-1].to(torch.int32)])
kv = torch.randn(N, 8192, device="cuda", dtype=torch.half)
cqn = torch.ones(128, device="cuda", dtype=torch.half)
for B in (256, 64, 16):
    cq = torch.randn(B, 1024, device="cuda", dtype=torch.half)
    o = torch.empty(B, 1024, device="cuda", dtype=torch.half)
    of, ln = off[:B].cuda(), lens[:B].cuda()
    ref = None
    for bs, w in ((32, 2), (32, 4), (64, 2), (64, 4), (128, 4), (128, 8), (16, 1), (16, 2)):
        kern.XBS, kern.XW = bs, w
        f = lambda: kern.attn_cross(cq, cqn, kv, 1, of, ln, o, 1e-5, 128 ** -0.5, 8, 128)
        f(); torch.cuda.synchronize()
        if ref is None:
            ref = o.clone()
        err = (o.float() - ref.float()).abs().max().item()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(20):
                f()
        g.replay(); torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(10):
            g.replay()
        e1.record(); torch.cuda.synchronize()
        us = e0.elapsed_time(e1) / 200 * 1000
        byts = 2 * int(lens[:B].sum()) * 1024 * 2
        print(f"B={B} BS={bs} W={w} {us:7.1f} us  {byts / us / 1e3:6.1f} GB/s  err={err:.4f}", flush=True)
