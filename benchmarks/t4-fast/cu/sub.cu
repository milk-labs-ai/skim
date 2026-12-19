// Skim subsampler front for sm_75: conv0 (1->C, 3x3, stride 2, pad 1) + bias + frame/freq mask + SiLU, then
// depthwise 3x3 stride 2 pad 1 + bias + frame mask, fused. x [B, T0, 128] fp16 (zero past each clip),
// out [B, T4, 32, C] fp16 (channels last). A block computes TT output frames x 32 freqs x 32*CPT channels: the
// input rows go to shared memory once, SiLU(conv0) is computed once per (t2, f2, c) into shared memory. Lanes run
// over channels (CPT channels per lane, so every broadcast read of the input feeds CPT FMAs), so every shared read is
// a broadcast or a contiguous row. YT = float reproduces the Triton kernel kern_enc._sub_conv01 bit for bit (same
// SiLU instructions and summation order) but is no faster than it on T4. YT = half rounds the SiLU output to fp16:
// about 4% faster end to end, but 16 more edits than 0.5.4 over full LibriSpeech test-clean + test-other (1,935
// vs 1,919), so the pipeline uses the Triton kernel unless SKIM_SUBK=1.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ float tsilu(float v) {  // Triton's v / (1 + tl.exp(-v)) for fp32 on sm_75
  float t = __fmul_rn(-v, 1.4426950408889634f), e, r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(t));
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(v), "f"(__fadd_rn(1.f, e)));
  return r;
}
__device__ __forceinline__ void yst(half *p, float v) { *p = __float2half_rn(v); }
__device__ __forceinline__ void yst(float *p, float v) { *p = v; }
__device__ __forceinline__ float yld(half v) { return __half2float(v); }
__device__ __forceinline__ float yld(float v) { return v; }

template <int TT, int CPT, typename YT>
__global__ void __launch_bounds__(256) sub01_k(const half *__restrict__ x, const half *__restrict__ w0,
                                               const half *__restrict__ b0, const half *__restrict__ w1,
                                               const half *__restrict__ b1, const int *__restrict__ len2,
                                               const int *__restrict__ len4, half *__restrict__ out, int T0, int T2,
                                               int T4, int C) {
  constexpr int F0 = 128, F2 = 64, F4 = 32, CB = 32 * CPT;
  constexpr int R0 = 4 * TT + 3, R2 = 2 * TT + 1;
  constexpr bool EXACT = sizeof(YT) == 4;
  __shared__ float xs[R0][F0 + 2];     // f0 = -1 .. 128 at index f0 + 1
  __shared__ YT ys[R2][F2 + 1][CB];  // f2 = -1 .. 63 at index f2 + 1
  const int b = blockIdx.z, a = blockIdx.x * TT, c0 = blockIdx.y * CB;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int t0base = 4 * a - 3, t2base = 2 * a - 1;
  const half *xb = x + (size_t)b * T0 * F0;
  for (int i = tid; i < R0 * (F0 + 2); i += 256) {
    int r = i / (F0 + 2), f = i % (F0 + 2) - 1, t0 = t0base + r;
    float v = 0.f;
    if (t0 >= 0 && t0 < T0 && f >= 0 && f < F0) v = __half2float(xb[(size_t)t0 * F0 + f]);
    xs[r][f + 1] = v;
  }
  float wa[CPT][9], wb[CPT][9], ba[CPT], bb[CPT];
#pragma unroll
  for (int u = 0; u < CPT; u++) {
    int c = c0 + lane + 32 * u;
#pragma unroll
    for (int k = 0; k < 9; k++) {
      wa[u][k] = __half2float(w0[c * 9 + k]);
      wb[u][k] = __half2float(w1[c * 9 + k]);
    }
    ba[u] = __half2float(b0[c]);
    bb[u] = __half2float(b1[c]);
  }
  const int l2 = len2[b], l4 = len4[b];
  __syncthreads();
  // conv0 rows t2 = t2base + r; its input rows t0 = 2 t2 - 1 + p sit at xs[2 r + p]
  for (int i = warp; i < R2 * (F2 + 1); i += 8) {
    int r = i / (F2 + 1), f2 = i % (F2 + 1) - 1, t2 = t2base + r;
    bool ok = f2 >= 0 && t2 >= 0 && t2 < T2 && t2 < l2;
    float v[CPT];
#pragma unroll
    for (int u = 0; u < CPT; u++) v[u] = ba[u];
    if (ok) {
#pragma unroll
      for (int p = 0; p < 3; p++)
#pragma unroll
        for (int q = 0; q < 3; q++) {
          float xv = xs[2 * r + p][2 * f2 + q];
#pragma unroll
          for (int u = 0; u < CPT; u++) v[u] = __fmaf_rn(xv, wa[u][p * 3 + q], v[u]);
        }
    }
#pragma unroll
    for (int u = 0; u < CPT; u++)
      yst(&ys[r][f2 + 1][lane + 32 * u],
          ok ? (EXACT ? tsilu(v[u]) : __fdividef(v[u], 1.f + __expf(-v[u]))) : 0.f);
  }
  __syncthreads();
  // depthwise rows t4 = a + tt; its input rows t2 = 2 t4 - 1 + i sit at ys[2 tt + i]
  for (int i = warp; i < TT * F4; i += 8) {
    int tt = i / F4, f4 = i % F4, t4 = a + tt;
    if (t4 >= T4) continue;
#pragma unroll
    for (int u = 0; u < CPT; u++) {
      float acc = EXACT ? 0.f : bb[u];
#pragma unroll
      for (int ii = 0; ii < 3; ii++)
#pragma unroll
        for (int j = 0; j < 3; j++)
          acc = __fmaf_rn(yld(ys[2 * tt + ii][2 * f4 + j][lane + 32 * u]), wb[u][ii * 3 + j], acc);
      if (EXACT) acc = __fadd_rn(acc, bb[u]);
      out[(((size_t)b * T4 + t4) * F4 + f4) * C + c0 + lane + 32 * u] = __float2half_rn(t4 < l4 ? acc : 0.f);
    }
  }
}

template <int TT, int CPT, typename YT>
static int launch(const void *x, const void *w0, const void *b0, const void *w1, const void *b1, const int *len2,
                  const int *len4, void *out, int B, int T0, int T2, int T4, int C, cudaStream_t st) {
  if (C % (32 * CPT)) return -1;
  dim3 g((T4 + TT - 1) / TT, C / (32 * CPT), B);
  sub01_k<TT, CPT, YT><<<g, 256, 0, st>>>((const half *)x, (const half *)w0, (const half *)b0, (const half *)w1,
                                      (const half *)b1, len2, len4, (half *)out, T0, T2, T4, C);
  return (int)cudaGetLastError();
}

// variant: 0 = TT2/CPT1, 1 = TT1/CPT2, 2 = TT2/CPT2, 3 = TT4/CPT1 (fp16 intermediate);
//          4 = TT1/CPT1, 5 = TT2/CPT1 (fp32 intermediate, same output as the Triton kernel)
extern "C" int sub_conv01(int variant, const void *x, const void *w0, const void *b0, const void *w1, const void *b1,
                          const int *len2, const int *len4, void *out, int B, int T0, int T2, int T4, int C,
                          void *stream) {
  if (B <= 0 || T4 <= 0) return 0;
  auto st = (cudaStream_t)stream;
  switch (variant) {
    case 0: return launch<2, 1, half>(x, w0, b0, w1, b1, len2, len4, out, B, T0, T2, T4, C, st);
    case 1: return launch<1, 2, half>(x, w0, b0, w1, b1, len2, len4, out, B, T0, T2, T4, C, st);
    case 2: return launch<2, 2, half>(x, w0, b0, w1, b1, len2, len4, out, B, T0, T2, T4, C, st);
    case 3: return launch<4, 1, half>(x, w0, b0, w1, b1, len2, len4, out, B, T0, T2, T4, C, st);
    case 4: return launch<1, 1, float>(x, w0, b0, w1, b1, len2, len4, out, B, T0, T2, T4, C, st);
    case 5: return launch<2, 1, float>(x, w0, b0, w1, b1, len2, len4, out, B, T0, T2, T4, C, st);
  }
  return -1;
}
