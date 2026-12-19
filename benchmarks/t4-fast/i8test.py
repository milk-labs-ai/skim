"""Build i8gemm.so and check it against a float reference; time it on encoder shapes."""
import ctypes, os, subprocess, torch
src, so = "/tmp/w/cu/i8gemm.cu", "/tmp/w/cu/i8gemm.so"
if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
    subprocess.run(["/tmp/cuda/bin/nvcc", "-O3", "-std=c++17", "-arch=sm_75", "--shared", "-Xcompiler", "-fPIC",
                    "--expt-relaxed-constexpr", "-I/tmp/cuda/cutlass/include", "-I/tmp/cuda/include",
                    "-L/tmp/cuda/lib", "-cudart", "shared", "-o", so, src], check=True)
lib = ctypes.CDLL(so)
lib.i8_gemm.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 8 + [ctypes.c_size_t, ctypes.c_void_p]
ws = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
st = torch.cuda.current_stream().cuda_stream
M = 16950
for N, K in [(4608, 768), (768, 2304), (2304, 768), (768, 768), (1536, 768)]:
    A = torch.randint(-127, 128, (M, K), dtype=torch.int8, device="cuda")
    B = torch.randint(-127, 128, (N, K), dtype=torch.int8, device="cuda")
    sa = torch.rand(M, device="cuda") * 1e-3
    sb = torch.rand(N, device="cuda") * 1e-3
    bias = torch.randn(N, device="cuda").half()
    D = torch.randn(M, N, device="cuda").half()
    D0 = D.clone()
    ref = (A[:256].double() @ B.double().t()) * sa[:256, None].double() * sb[None].double() + bias.double()
    row = [f"N={N} K={K}"]
    for cfg in (0, 1):
        for res in (0, 1):
            D.copy_(D0)
            r = lib.i8_gemm(cfg, res, M, N, K, A.data_ptr(), B.data_ptr(), sa.data_ptr(), sb.data_ptr(),
                            bias.data_ptr(), D.data_ptr(), ws.data_ptr(), ws.numel(), st)
            if r:
                row.append(f"c{cfg}r{res}:err{r}")
                continue
            want = ref + (D0[:256].double() if res else 0)
            err = ((D[:256].double() - want).abs().max() / want.abs().max()).item()
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record()
            for _ in range(20):
                lib.i8_gemm(cfg, res, M, N, K, A.data_ptr(), B.data_ptr(), sa.data_ptr(), sb.data_ptr(),
                            bias.data_ptr(), D.data_ptr(), ws.data_ptr(), ws.numel(), st)
            e.record(); torch.cuda.synchronize()
            row.append(f"c{cfg}r{res}:{2*M*N*K/(s.elapsed_time(e)/20)/1e9:.1f}T(rel{err:.1e})")
    print(" ".join(row), flush=True)
