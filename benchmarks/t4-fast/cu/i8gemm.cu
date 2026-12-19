// INT8 tensor-core GEMMs for sm_75 with fused per-row/per-column dequant, bias and residual (CUTLASS 2.x EVT).
//   kind 0: D[m,n] = sa[m] * (acc[m,n] * sb[n]) + bias[n]
//   kind 1: D[m,n] = D[m,n] + sa[m] * (acc[m,n] * sb[n]) + bias[n]     (residual add, in place)
// A [M,K] int8 row-major (activations), B [N,K] int8 row-major (weights, i.e. column-major KxN), D fp16 [M,N].
#include <cuda_runtime.h>
#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/gemm_coord.h"
#include "cutlass/arch/mma_sm75.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"

using namespace cute;
namespace tb = cutlass::epilogue::threadblock;
using half_t = cutlass::half_t;
constexpr auto RN = cutlass::FloatRoundStyle::round_to_nearest;

template <typename TileShape, typename WarpShape, int Stages, bool Residual>
struct I8Gemm {
  using TM = tb::OutputTileThreadLayout<TileShape, WarpShape, float, 4, 1>;
  using Accum = tb::VisitorAccFetch;
  using SA = tb::VisitorColBroadcast<TM, float, Stride<Int<1>, Int<0>, Int<0>>>;
  using SB = tb::VisitorRowBroadcast<TM, float, Stride<Int<0>, Int<1>, Int<0>>>;
  using Bias = tb::VisitorRowBroadcast<TM, half_t, Stride<Int<0>, Int<1>, Int<0>>>;
  using Mul = tb::VisitorCompute<cutlass::multiplies, float, float, RN>;
  using E0 = tb::Sm80EVT<Mul, SB, Accum>;
  using OutT = std::conditional_t<Residual, float, half_t>;
  using Fma = tb::VisitorCompute<cutlass::homogeneous_multiply_add, OutT, float, RN>;
  using E1 = tb::Sm80EVT<Fma, SA, E0, Bias>;
  using Cin = tb::VisitorAuxLoad<TM, half_t, Stride<int64_t, Int<1>, Int<0>>>;
  using Add = tb::VisitorCompute<cutlass::plus, half_t, float, RN>;
  using E2 = tb::Sm80EVT<Add, E1, Cin>;
  using Top = std::conditional_t<Residual, E2, E1>;
  using D = tb::VisitorAuxStore<TM, half_t, RN, Stride<int64_t, Int<1>, Int<0>>>;
  using EVTD = tb::Sm80EVT<D, Top>;
  using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      int8_t, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 16,
      int8_t, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, 16,
      float, cutlass::layout::RowMajor, 4, int32_t, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm75,
      TileShape, WarpShape, cutlass::gemm::GemmShape<8, 8, 16>, EVTD,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>, Stages, cutlass::arch::OpMultiplyAddSaturate,
      1>::GemmKernel;
  using Op = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

  static int run(int M, int N, int K, const int8_t *A, const int8_t *B, const float *sa, const float *sb,
                 const half_t *bias, half_t *Dp, void *ws, size_t ws_size, cudaStream_t st) {
    using StrideD = Stride<int64_t, Int<1>, Int<0>>;
    StrideD sd{(int64_t)N, Int<1>{}, Int<0>{}};
    typename SA::Arguments a_args{sa};
    typename SB::Arguments b_args{sb};
    typename Bias::Arguments bias_args{bias};
    typename E0::Arguments e0{b_args, {}, {}};
    typename E1::Arguments e1{a_args, e0, bias_args, {}};
    typename Top::Arguments top = [&] {
      if constexpr (Residual) {
        typename Cin::Arguments c_args{Dp, half_t(0), sd};
        return typename Top::Arguments{e1, c_args, {}};
      } else {
        return e1;
      }
    }();
    typename EVTD::Arguments epi{top, {Dp, sd}};
    typename Op::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm,
                                {M, N, K}, 1, epi, A, B, nullptr, nullptr, 0, 0, 0, 0,
                                (int64_t)K, (int64_t)K, (int64_t)N, (int64_t)N};
    Op op;
    if (op.get_workspace_size(args) > ws_size) return -4;
    if (op.can_implement(args) != cutlass::Status::kSuccess) return -1;
    if (op.initialize(args, ws, st) != cutlass::Status::kSuccess) return -2;
    return op.run(st) == cutlass::Status::kSuccess ? 0 : -3;
  }
};

using T128 = cutlass::gemm::GemmShape<128, 128, 64>;
using T256 = cutlass::gemm::GemmShape<128, 256, 64>;
using W64 = cutlass::gemm::GemmShape<64, 64, 64>;

using T64 = cutlass::gemm::GemmShape<64, 64, 64>;
using W32 = cutlass::gemm::GemmShape<32, 32, 64>;
using T6432 = cutlass::gemm::GemmShape<64, 32, 64>;
using T3232 = cutlass::gemm::GemmShape<32, 32, 64>;

extern "C" int i8_gemm(int cfg, int residual, int M, int N, int K, const void *A, const void *B, const float *sa,
                       const float *sb, const void *bias, void *D, void *ws, size_t ws_size, void *stream) {
  auto st = (cudaStream_t)stream;
  auto a = (const int8_t *)A;
  auto b = (const int8_t *)B;
  auto bi = (const half_t *)bias;
  auto d = (half_t *)D;
  if (cfg == 2) {  // small M (decoder steps)
    return residual ? I8Gemm<T64, W32, 2, true>::run(M, N, K, a, b, sa, sb, bi, d, ws, ws_size, st)
                    : I8Gemm<T64, W32, 2, false>::run(M, N, K, a, b, sa, sb, bi, d, ws, ws_size, st);
  }
  if (cfg == 3) {
    return residual ? I8Gemm<T6432, W32, 2, true>::run(M, N, K, a, b, sa, sb, bi, d, ws, ws_size, st)
                    : I8Gemm<T6432, W32, 2, false>::run(M, N, K, a, b, sa, sb, bi, d, ws, ws_size, st);
  }
  if (cfg == 4) {
    return residual ? I8Gemm<T3232, W32, 2, true>::run(M, N, K, a, b, sa, sb, bi, d, ws, ws_size, st)
                    : I8Gemm<T3232, W32, 2, false>::run(M, N, K, a, b, sa, sb, bi, d, ws, ws_size, st);
  }
  if (cfg == 0) {
    return residual ? I8Gemm<T128, W64, 2, true>::run(M, N, K, a, b, sa, sb, bi, d, ws, ws_size, st)
                    : I8Gemm<T128, W64, 2, false>::run(M, N, K, a, b, sa, sb, bi, d, ws, ws_size, st);
  }
  return residual ? I8Gemm<T256, W64, 2, true>::run(M, N, K, a, b, sa, sb, bi, d, ws, ws_size, st)
                  : I8Gemm<T256, W64, 2, false>::run(M, N, K, a, b, sa, sb, bi, d, ws, ws_size, st);
}
