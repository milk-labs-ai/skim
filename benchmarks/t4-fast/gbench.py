"""Decoder GEMM shapes: fp16 cuBLAS vs INT8 CUTLASS configs (kernel time via CUDA graphs)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fast"))
import torch
import i8

def t_graph(fn, reps=20, iters=10):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay(); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(iters):
        g.replay()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / (reps * iters) * 1000  # us

def main():
    shapes = [(2048, 1024), (1024, 1024), (6144, 1024), (1024, 3072), (16384, 1024)]
    cfgs = [int(c) for c in (sys.argv[1] if len(sys.argv) > 1 else "0,2,3,4").split(",")]
    print("M N K fp16 " + " ".join(f"c{c}" for c in cfgs))
    tot = {}
    for M in (4, 16, 32, 64, 128, 256):
        for N, K in shapes:
            a = torch.randn(M, K, device="cuda", dtype=torch.half)
            w = torch.randn(N, K, device="cuda", dtype=torch.half)
            o = torch.empty(M, N, device="cuda", dtype=torch.half)
            r = [t_graph(lambda: torch.mm(a, w.t(), out=o))]
            qa = torch.randint(-127, 127, (M, K), device="cuda", dtype=torch.int8)
            qw = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
            sa = torch.rand(M, device="cuda"); sw = torch.rand(N, device="cuda")
            b = torch.zeros(N, device="cuda", dtype=torch.half)
            for c in cfgs:
                r.append(t_graph(lambda: i8.gemm(qa, sa, qw, sw, b, o, cfg=c)))
            print(M, N, K, " ".join(f"{x:7.1f}" for x in r), flush=True)


if __name__ == "__main__":
    main()
