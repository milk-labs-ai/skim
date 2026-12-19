// CUTLASS INT8 tensor-core GEMM throughput probe for sm_75: D[M,N] (fp16) = alpha * A[M,K] (s8, row) x B[N,K]^T (s8).
#include <cstdio>
#include <cuda_runtime.h>
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/epilogue/thread/linear_combination.h"

template <int TM, int TN, int TK, int WM, int WN, int WK, int S>
struct Cfg {
  using Gemm = cutlass::gemm::device::Gemm<
      int8_t, cutlass::layout::RowMajor, int8_t, cutlass::layout::ColumnMajor, cutlass::half_t,
      cutlass::layout::RowMajor, int32_t, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
      cutlass::gemm::GemmShape<TM, TN, TK>, cutlass::gemm::GemmShape<WM, WN, WK>, cutlass::gemm::GemmShape<8, 8, 16>,
      cutlass::epilogue::thread::LinearCombination<cutlass::half_t, 8, int32_t, float>,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>, S>;
  static int run(int M, int N, int K, const void *A, const void *B, void *D, float alpha, cudaStream_t st) {
    typename Gemm::Arguments args({M, N, K}, {(const int8_t *)A, K}, {(const int8_t *)B, K},
                                  {(cutlass::half_t *)D, N}, {(cutlass::half_t *)D, N}, {alpha, 0.0f});
    Gemm g;
    if (g.can_implement(args) != cutlass::Status::kSuccess) return -1;
    if (g.initialize(args, nullptr, st) != cutlass::Status::kSuccess) return -2;
    return g(st) == cutlass::Status::kSuccess ? 0 : -3;
  }
};

extern "C" int i8gemm(int cfg, int M, int N, int K, const void *A, const void *B, void *D, float alpha, void *st) {
  cudaStream_t s = (cudaStream_t)st;
  switch (cfg) {
    case 0: return Cfg<128, 256, 64, 64, 64, 64, 2>::run(M, N, K, A, B, D, alpha, s);
    case 1: return Cfg<256, 128, 64, 64, 64, 64, 2>::run(M, N, K, A, B, D, alpha, s);
    case 2: return Cfg<128, 128, 64, 64, 64, 64, 2>::run(M, N, K, A, B, D, alpha, s);
    case 3: return Cfg<64, 128, 64, 32, 64, 64, 2>::run(M, N, K, A, B, D, alpha, s);
    case 4: return Cfg<128, 64, 64, 64, 32, 64, 2>::run(M, N, K, A, B, D, alpha, s);
    case 5: return Cfg<64, 64, 64, 32, 32, 64, 2>::run(M, N, K, A, B, D, alpha, s);
    case 6: return Cfg<128, 256, 32, 64, 64, 32, 2>::run(M, N, K, A, B, D, alpha, s);
    case 7: return Cfg<256, 128, 32, 64, 64, 32, 2>::run(M, N, K, A, B, D, alpha, s);
  }
  return -9;
}
