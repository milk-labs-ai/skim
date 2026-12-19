"""Fused CUDA subsampler front (cu/sub.cu variants) vs the Triton kernel: max diff and time on one bucket."""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fast"))
import torch
import kern_enc, subk
torch.manual_seed(0)
B, T0, C = 64, 1073, 256
x = torch.randn(B, T0, 128, device="cuda", dtype=torch.half)
lens = torch.randint(600, T0 + 1, (B,), device="cuda", dtype=torch.int32)
lens[0] = T0
x[torch.arange(T0, device="cuda")[None, :] >= lens[:, None]] = 0
w0, b0, w1, b1 = (torch.randn(C, 9, device="cuda", dtype=torch.half) * 0.3, torch.randn(C, device="cuda", dtype=torch.half) * 0.1,
                  torch.randn(C, 9, device="cuda", dtype=torch.half) * 0.3, torch.randn(C, device="cuda", dtype=torch.half) * 0.1)
l2 = (lens - 1) // 2 + 1
l4 = (l2 - 1) // 2 + 1
T2 = (T0 - 1) // 2 + 1
T4 = (T2 - 1) // 2 + 1
a = kern_enc.sub_conv01(x, w0, b0, w1, b1, l2, l4, T2, T4)
for v in range(6):
    b = subk.sub_conv01(x, w0, b0, w1, b1, l2, l4, T2, T4, variant=v)
    d = (a.float() - b.float()).abs()
    print("variant", v, "max abs diff", d.max().item(), "mean", d.mean().item(), "ref mean abs", a.float().abs().mean().item())
def bench(f, n=20):
    f(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1000
print("triton ms", bench(lambda: kern_enc.sub_conv01(x, w0, b0, w1, b1, l2, l4, T2, T4)))
for v in range(6):
    print("cuda variant", v, "ms", bench(lambda: subk.sub_conv01(x, w0, b0, w1, b1, l2, l4, T2, T4, variant=v)))
