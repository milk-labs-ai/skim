import ctypes, subprocess, sys, torch, os
src = "/tmp/w/cu/i8bench.cu"; so = "/tmp/w/cu/i8bench.so"
if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
    subprocess.run(["/tmp/cuda/bin/nvcc", "-O3", "-std=c++17", "-arch=sm_75", "--shared", "-Xcompiler", "-fPIC",
                    "-I/tmp/cuda/cutlass/include", "-I/tmp/cuda/include", "-o", so, src], check=True)
lib = ctypes.CDLL(so)
lib.i8gemm.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 3 + [ctypes.c_float, ctypes.c_void_p]
M = 16960
st = torch.cuda.current_stream().cuda_stream
for N, K in [(4608, 768), (768, 2304), (2304, 768), (768, 768), (1536, 768)]:
    A = torch.randint(-127, 127, (M, K), dtype=torch.int8, device="cuda")
    B = torch.randint(-127, 127, (N, K), dtype=torch.int8, device="cuda")
    D = torch.empty(M, N, dtype=torch.float16, device="cuda")
    ref = (A[:64].float() @ B.float().t()) * 1e-4
    row = [f"N={N} K={K}"]
    for cfg in range(8):
        r = lib.i8gemm(cfg, M, N, K, A.data_ptr(), B.data_ptr(), D.data_ptr(), 1e-4, st)
        if r != 0:
            row.append(f"c{cfg}:err{r}"); continue
        torch.cuda.synchronize()
        err = (D[:64].float() - ref).abs().max().item()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(20):
            lib.i8gemm(cfg, M, N, K, A.data_ptr(), B.data_ptr(), D.data_ptr(), 1e-4, st)
        e.record(); torch.cuda.synchronize()
        ms = s.elapsed_time(e) / 20
        row.append(f"c{cfg}:{2*M*N*K/ms/1e9:.1f}T({err:.2g})")
    # fp16 cuBLAS reference
    a, b = A.half(), B.half()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(20):
        torch.mm(a, b.t())
    e.record(); torch.cuda.synchronize()
    row.append(f"fp16:{2*M*N*K/(s.elapsed_time(e)/20)/1e9:.1f}T")
    print(" ".join(row), flush=True)
