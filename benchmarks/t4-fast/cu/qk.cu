// Fused per-row INT8 activation quantizers for the Skim encoder on sm_75 (one warp per row).
// Rows are split into 128-wide blocks; lane l holds elements 4l..4l+3 of every block. Optional block
// Walsh-Hadamard rotation (Sylvester order, scaled by 1/sqrt(128)), so x @ blockdiag(H) matches the weights.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float r16(float v) { return __half2float(__float2half_rn(v)); }

__device__ __forceinline__ void load4(const half *p, float v[4]) {
  uint2 u = *reinterpret_cast<const uint2 *>(p);
  half2 a = *reinterpret_cast<half2 *>(&u.x), b = *reinterpret_cast<half2 *>(&u.y);
  float2 fa = __half22float2(a), fb = __half22float2(b);
  v[0] = fa.x; v[1] = fa.y; v[2] = fb.x; v[3] = fb.y;
}
__device__ __forceinline__ void store4h(half *p, const float v[4]) {
  half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
  uint2 u;
  u.x = *reinterpret_cast<uint32_t *>(&a);
  u.y = *reinterpret_cast<uint32_t *>(&b);
  *reinterpret_cast<uint2 *>(p) = u;
}
__device__ __forceinline__ void store4q(int8_t *p, const float v[4], float sc) {
  uint32_t w = 0;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    int q = __float2int_rn(v[j] * sc);
    q = max(-127, min(127, q));
    w |= (uint32_t)(uint8_t)(int8_t)q << (8 * j);
  }
  *reinterpret_cast<uint32_t *>(p) = w;
}

__device__ __forceinline__ void fwht128(float v[4], int lane) {
  float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float o = __shfl_xor_sync(0xffffffffu, v[j], m);
      v[j] = (lane & m) ? (o - v[j]) : (v[j] + o);
    }
  }
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] *= 0.08838834764831845f;
}

// Quantize v[NB][4] of one row (already in registers): amax over the row, store int8 + scale.
template <int NB>
__device__ __forceinline__ void quant_row(float (&v)[NB][4], int8_t *q, float *s, int lane) {
  float am = 0.f;
#pragma unroll
  for (int b = 0; b < NB; b++)
#pragma unroll
    for (int j = 0; j < 4; j++) am = fmaxf(am, fabsf(v[b][j]));
  am = warp_max(am);
  float sc = am > 0.f ? 127.f / am : 0.f;
#pragma unroll
  for (int b = 0; b < NB; b++) store4q(q + b * 128 + lane * 4, v[b], sc);
  if (lane == 0) *s = am / 127.f;
}

// h = rms(x) per row (no weight; folded into the next GEMM), quantized. Optional fp16 copy of h.
template <int NB>
__global__ void rms_q_k(const half *__restrict__ x, int8_t *__restrict__ q, float *__restrict__ s,
                        half *__restrict__ hout, int M, float eps) {
  int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (row >= M) return;
  const half *xr = x + (size_t)row * NB * 128;
  float v[NB][4];
  float ss = 0.f;
#pragma unroll
  for (int b = 0; b < NB; b++) {
    load4(xr + b * 128 + lane * 4, v[b]);
#pragma unroll
    for (int j = 0; j < 4; j++) ss += v[b][j] * v[b][j];
  }
  ss = warp_sum(ss);
  float r = rsqrtf(ss / (NB * 128) + eps);
#pragma unroll
  for (int b = 0; b < NB; b++)
#pragma unroll
    for (int j = 0; j < 4; j++) v[b][j] = r16(v[b][j] * r);
  if (hout) {
#pragma unroll
    for (int b = 0; b < NB; b++) store4h(hout + (size_t)row * NB * 128 + b * 128 + lane * 4, v[b]);
  }
  quant_row<NB>(v, q + (size_t)row * NB * 128, s + row, lane);
}

// a = silu(gate) * up (fp16 rounding as the FP16 path), block-Hadamard rotated, quantized. gu [M, 2F].
// WPR warps per row (NB / WPR blocks each), RPB rows per thread block; row amax combined through shared memory.
template <int NB, int WPR, int RPB>
__global__ void swiglu_q_k(const half *__restrict__ gu, int8_t *__restrict__ q, float *__restrict__ s, int M) {
  __shared__ float red[RPB][WPR];
  int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int rb = w / WPR, part = w % WPR;
  int row = blockIdx.x * RPB + rb;
  constexpr int F = NB * 128, NBW = NB / WPR;
  float v[NBW][4];
  float am = 0.f;
  if (row < M) {
    const half *g = gu + (size_t)row * 2 * F + part * NBW * 128;
#pragma unroll
    for (int b = 0; b < NBW; b++) {
      float a[4], u[4];
      load4(g + b * 128 + lane * 4, a);
      load4(g + F + b * 128 + lane * 4, u);
#pragma unroll
      for (int j = 0; j < 4; j++) v[b][j] = r16(r16(a[j] / (1.f + __expf(-a[j]))) * u[j]);
      fwht128(v[b], lane);
#pragma unroll
      for (int j = 0; j < 4; j++) am = fmaxf(am, fabsf(v[b][j]));
    }
  }
  am = warp_max(am);
  if (lane == 0) red[rb][part] = am;
  __syncthreads();
  if (row >= M) return;
  am = red[rb][0];
#pragma unroll
  for (int i = 1; i < WPR; i++) am = fmaxf(am, red[rb][i]);
  float sc = am > 0.f ? 127.f / am : 0.f;
  int8_t *qr = q + (size_t)row * F + part * NBW * 128;
#pragma unroll
  for (int b = 0; b < NBW; b++) store4q(qr + b * 128 + lane * 4, v[b], sc);
  if (lane == 0 && part == 0) s[row] = am / 127.f;
}

// Attention output rows: out row r = concat_h o[bi[r], h, t[r], :] (D = 96, 8 heads), rotated, quantized.
template <int NB, int D>
__global__ void heads_q_k(const half *__restrict__ o, const int *__restrict__ bi, const int *__restrict__ ti,
                          long long sb, long long sh, long long st, int8_t *__restrict__ q, float *__restrict__ s,
                          int M) {
  int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (row >= M) return;
  const half *base = o + (long long)bi[row] * sb + (long long)ti[row] * st;
  float v[NB][4];
#pragma unroll
  for (int b = 0; b < NB; b++) {
    int e = b * 128 + lane * 4;
    load4(base + (e / D) * sh + (e % D), v[b]);
    fwht128(v[b], lane);
  }
  quant_row<NB>(v, q + (size_t)row * NB * 128, s + row, lane);
}

// Conv module middle, two passes. glu_k: g = a * sigmoid(gate) (fp16, as the FP16 path rounds it) for p [M, 2C].
// dw_q_k: depthwise conv K over frames of the same clip with zero padding (w [K, C], b [C]), SiLU, rotated,
// quantized; one warp per row, taps read from g through L1/L2.
__global__ void glu_k(const half *__restrict__ p, half *__restrict__ g, int M, int C) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;  // one thread per 8 channels
  int cpr = C / 8;
  if (i >= (long long)M * cpr) return;
  long long r = i / cpr;
  int c = (int)(i % cpr) * 8;
  uint4 ua = *reinterpret_cast<const uint4 *>(p + r * 2 * C + c);
  uint4 ug = *reinterpret_cast<const uint4 *>(p + r * 2 * C + C + c);
  const half2 *ha = reinterpret_cast<const half2 *>(&ua), *hg = reinterpret_cast<const half2 *>(&ug);
  uint4 uo;
  half2 *ho = reinterpret_cast<half2 *>(&uo);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float2 fa = __half22float2(ha[j]), fg = __half22float2(hg[j]);
    float s0 = r16(1.f / (1.f + __expf(-fg.x))), s1 = r16(1.f / (1.f + __expf(-fg.y)));
    ho[j] = __floats2half2_rn(fa.x * s0, fa.y * s1);
  }
  *reinterpret_cast<uint4 *>(g + r * C + c) = uo;
}

template <int NB, int K>
__global__ void dw_q_k(const half *__restrict__ g, const half *__restrict__ w, const half *__restrict__ bias,
                       const int *__restrict__ pos, const int *__restrict__ len, int8_t *__restrict__ q,
                       float *__restrict__ s, int M) {
  int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (row >= M) return;
  constexpr int C = NB * 128;
  int t = pos[row], L = len[row];
  float v[NB][4];
#pragma unroll
  for (int b = 0; b < NB; b++) load4(bias + b * 128 + lane * 4, v[b]);
#pragma unroll
  for (int k = 0; k < K; k++) {
    int tt = t + k - K / 2;
    if (tt < 0 || tt >= L) continue;
    const half *gr = g + (long long)(row + k - K / 2) * C;
#pragma unroll
    for (int b = 0; b < NB; b++) {
      int c = b * 128 + lane * 4;
      float gv[4], wk[4];
      load4(gr + c, gv);
      load4(w + k * C + c, wk);
#pragma unroll
      for (int j = 0; j < 4; j++) v[b][j] += gv[j] * wk[j];
    }
  }
#pragma unroll
  for (int b = 0; b < NB; b++) {
#pragma unroll
    for (int j = 0; j < 4; j++) v[b][j] = r16(v[b][j] / (1.f + __expf(-v[b][j])));
    fwht128(v[b], lane);
  }
  quant_row<NB>(v, q + (size_t)row * C, s + row, lane);
}

// Encoder attention prep, one block per row, one thread per 8 elements of q|k|v (288 threads). q/k: RMS-norm per
// head (weights qn/kn), rotate-half RoPE at position pos[r]; v: copied. Writes the flat per-bucket buffers at
// base[r] + h * hs[r] + d.
__global__ void __launch_bounds__(288) qkv_rope_k(const half *__restrict__ qkv, const half *__restrict__ qn,
                                                  const half *__restrict__ kn, const half *__restrict__ cosb,
                                                  const half *__restrict__ sinb, const int *__restrict__ pos,
                                                  const long long *__restrict__ base, const int *__restrict__ hs,
                                                  half *__restrict__ qo, half *__restrict__ ko, half *__restrict__ vo,
                                                  float eps) {
  constexpr int H = 8, D = 96, CPH = D / 8;  // 12 chunks of 8 per head
  __shared__ float ss[2 * H * CPH];
  __shared__ __align__(16) float xs[2 * H * D];
  int r = blockIdx.x, t = threadIdx.x;
  int part = t / (H * CPH), hc = t % (H * CPH), h = hc / CPH, off = (hc % CPH) * 8;
  float x[8];
  {
    uint4 u = *reinterpret_cast<const uint4 *>(qkv + (size_t)r * 3 * H * D + t * 8);
    const half2 *hp = reinterpret_cast<const half2 *>(&u);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float2 f = __half22float2(hp[j]);
      x[2 * j] = f.x;
      x[2 * j + 1] = f.y;
    }
  }
  long long dst = base[r] + (long long)h * hs[r] + off;
  if (part < 2) {
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) a += x[j] * x[j];
    ss[t] = a;
  }
  __syncthreads();
  if (part == 2) {
    float4 o;
    half2 *op = reinterpret_cast<half2 *>(&o);
#pragma unroll
    for (int j = 0; j < 4; j++) op[j] = __floats2half2_rn(x[2 * j], x[2 * j + 1]);
    *reinterpret_cast<float4 *>(vo + dst) = o;
    return;
  }
  float tot = 0.f;
  int h0 = part * H * CPH + h * CPH;
#pragma unroll
  for (int i = 0; i < CPH; i++) tot += ss[h0 + i];
  float inv = rsqrtf(tot / D + eps);
  const half *wt = (part == 0 ? qn : kn) + off;
  float xn[8];
#pragma unroll
  for (int j = 0; j < 8; j++) xn[j] = r16(r16(x[j] * inv) * __half2float(wt[j]));
  float *xr = xs + part * H * D + h * D;
#pragma unroll
  for (int j = 0; j < 8; j++) xr[off + j] = xn[j];
  __syncthreads();
  int po = off < D / 2 ? off + D / 2 : off - D / 2;
  float sign = off < D / 2 ? -1.f : 1.f;
  int tp = pos[r];
  float4 o;
  half2 *op = reinterpret_cast<half2 *>(&o);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float c0 = __half2float(cosb[tp * D + off + 2 * j]), c1 = __half2float(cosb[tp * D + off + 2 * j + 1]);
    float s0 = __half2float(sinb[tp * D + off + 2 * j]), s1 = __half2float(sinb[tp * D + off + 2 * j + 1]);
    float o0 = xn[2 * j] * c0 + sign * xr[po + 2 * j] * s0;
    float o1 = xn[2 * j + 1] * c1 + sign * xr[po + 2 * j + 1] * s1;
    op[j] = __floats2half2_rn(o0, o1);
  }
  *reinterpret_cast<float4 *>((part == 0 ? qo : ko) + dst) = o;
}

// Generic: rows of x [M, NB*128] (row stride ld), optional SiLU, optional rotation, quantized.
template <int NB>
__global__ void quant_k(const half *__restrict__ x, long long ld, const long long *__restrict__ idx, int silu, int rot,
                        int8_t *__restrict__ q, float *__restrict__ s, int M) {
  int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (row >= M) return;
  const half *xr = x + (idx ? idx[row] : (long long)row) * ld;
  float v[NB][4];
#pragma unroll
  for (int b = 0; b < NB; b++) {
    load4(xr + b * 128 + lane * 4, v[b]);
    if (silu) {
#pragma unroll
      for (int j = 0; j < 4; j++) v[b][j] = r16(v[b][j] / (1.f + __expf(-v[b][j])));
    }
    if (rot) fwht128(v[b], lane);
  }
  quant_row<NB>(v, q + (size_t)row * NB * 128, s + row, lane);
}

static inline dim3 grid(int M) { return dim3((M + 7) / 8); }
#define ST (cudaStream_t) stream

extern "C" {
int rms_q(int C, const void *x, void *q, float *s, void *hout, int M, float eps, void *stream) {
  if (M <= 0) return 0;
  if (C == 768) rms_q_k<6><<<grid(M), 256, 0, ST>>>((const half *)x, (int8_t *)q, s, (half *)hout, M, eps);
  else if (C == 1024) rms_q_k<8><<<grid(M), 256, 0, ST>>>((const half *)x, (int8_t *)q, s, (half *)hout, M, eps);
  else return -1;
  return (int)cudaGetLastError();
}
int swiglu_q(int F, const void *gu, void *q, float *s, int M, void *stream) {
  if (M <= 0) return 0;
  if (F == 2304) swiglu_q_k<18, 3, 2><<<(M + 1) / 2, 192, 0, ST>>>((const half *)gu, (int8_t *)q, s, M);
  else if (F == 3072) swiglu_q_k<24, 3, 2><<<(M + 1) / 2, 192, 0, ST>>>((const half *)gu, (int8_t *)q, s, M);
  else return -1;
  return (int)cudaGetLastError();
}
int heads_q(int C, const void *o, const int *bi, const int *ti, long long sb, long long sh, long long st, void *q,
            float *s, int M, void *stream) {
  if (C != 768 || M <= 0) return M <= 0 ? 0 : -1;
  heads_q_k<6, 96><<<grid(M), 256, 0, ST>>>((const half *)o, bi, ti, sb, sh, st, (int8_t *)q, s, M);
  return (int)cudaGetLastError();
}
int glu_dw_q(int C, int K, const void *p, const void *w, const void *b, const int *pos, const int *len, void *q,
             float *s, int M, void *g, void *stream) {
  if (C != 768 || K != 9 || M <= 0) return M <= 0 ? 0 : -1;
  long long n = (long long)M * (C / 8);
  glu_k<<<(unsigned)((n + 255) / 256), 256, 0, ST>>>((const half *)p, (half *)g, M, C);
  dw_q_k<6, 9><<<grid(M), 256, 0, ST>>>((const half *)g, (const half *)w, (const half *)b, pos, len, (int8_t *)q,
                                        s, M);
  return (int)cudaGetLastError();
}
int qkv_rope(const void *qkv, const void *qn, const void *kn, const void *cosb, const void *sinb, const int *pos,
             const long long *base, const int *hs, void *qo, void *ko, void *vo, float eps, int M, void *stream) {
  if (M <= 0) return 0;
  qkv_rope_k<<<M, 288, 0, ST>>>((const half *)qkv, (const half *)qn, (const half *)kn, (const half *)cosb,
                                    (const half *)sinb, pos, base, hs, (half *)qo, (half *)ko, (half *)vo, eps);
  return (int)cudaGetLastError();
}
int quant(int W, const void *x, long long ld, const long long *idx, int silu, int rot, void *q, float *s, int M,
          void *stream) {
  if (M <= 0) return 0;
  switch (W) {
    case 768: quant_k<6><<<grid(M), 256, 0, ST>>>((const half *)x, ld, idx, silu, rot, (int8_t *)q, s, M); break;
    case 1024: quant_k<8><<<grid(M), 256, 0, ST>>>((const half *)x, ld, idx, silu, rot, (int8_t *)q, s, M); break;
    case 2304: quant_k<18><<<grid(M), 256, 0, ST>>>((const half *)x, ld, idx, silu, rot, (int8_t *)q, s, M); break;
    case 4096: quant_k<32><<<grid(M), 256, 0, ST>>>((const half *)x, ld, idx, silu, rot, (int8_t *)q, s, M); break;
    default: return -1;
  }
  return (int)cudaGetLastError();
}
}
