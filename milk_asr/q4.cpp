// Skim CPU decoder kernel: y[M,N] = x[M,K] * W[N,K]^T for small M.
// W is the release's symmetric 4-bit weight, (q - 8) * scale with one FP16 scale
// per 128 inputs, reconstructed exactly in FP32 registers. Products and sums are FP32.
// Packed layout per output row and group: byte j holds input j (low nibble) and
// input 64 + j (high nibble).
#include <immintrin.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "fwht.h"
#include "vmath.h"

namespace {

// The weights stream from memory once per step. Requesting them a few rows ahead
// keeps enough lines in flight; without it the loop waits on memory latency.
constexpr int kAhead = 2048;

template <int MB>
void rows(int N, int K, const float* x, const uint8_t* qw, const float* sc,
          float* y, int ldy) {
  const int G = K / 128;
  const __m512 base = _mm512_setr_ps(-8, -7, -6, -5, -4, -3, -2, -1,
                                     0, 1, 2, 3, 4, 5, 6, 7);
  const __m512i low = _mm512_set1_epi32(15);
  for (int n = 0; n < N; ++n) {
    const uint8_t* q = qw + (size_t)n * (K / 2);
    const float* s = sc + (size_t)n * G;
    __m512 acc[MB][2];
    for (int m = 0; m < MB; ++m) acc[m][0] = acc[m][1] = _mm512_setzero_ps();
    for (int g = 0; g < G; ++g) {
      const __m512 lut = _mm512_mul_ps(base, _mm512_set1_ps(s[g]));
      const uint8_t* qg = q + g * 64;
      _mm_prefetch(reinterpret_cast<const char*>(qg + kAhead), _MM_HINT_T0);
      const float* xg = x + g * 128;
      __m512 w[8];
      for (int c = 0; c < 4; ++c) {
        __m512i v = _mm512_cvtepu8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(qg + 16 * c)));
        w[c] = _mm512_permutexvar_ps(_mm512_and_si512(v, low), lut);
        w[4 + c] = _mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), lut);
      }
      for (int m = 0; m < MB; ++m) {
        const float* xm = xg + (size_t)m * K;
        for (int c = 0; c < 8; ++c)
          acc[m][c & 1] = _mm512_fmadd_ps(_mm512_loadu_ps(xm + 16 * c), w[c],
                                          acc[m][c & 1]);
      }
    }
    for (int m = 0; m < MB; ++m)
      y[(size_t)m * ldy + n] =
          _mm512_reduce_add_ps(_mm512_add_ps(acc[m][0], acc[m][1]));
  }
}

typedef void (*Fn)(int, int, const float*, const uint8_t*, const float*, float*,
                   int);
const Fn table[9] = {nullptr,  rows<1>, rows<2>, rows<3>, rows<4>,
                     rows<5>, rows<6>, rows<7>, rows<8>};

// Normalized Walsh-Hadamard transform of each 128-value block.
void hadamard(int M, int K, const float* x, float* out) {
  for (size_t b = 0; b < (size_t)M * K; b += 128) {
    __m512 v[8];
    for (int j = 0; j < 8; ++j) v[j] = _mm512_loadu_ps(x + b + 16 * j);
    skim::rotate128(v);
    for (int j = 0; j < 8; ++j) _mm512_storeu_ps(out + b + 16 * j, v[j]);
  }
}

}  // namespace

extern "C" int q4_hadamard(int M, int K, const float* x, float* out) {
  if (M < 1 || K < 128 || K % 128) return 0;
  hadamard(M, K, x, out);
  return 1;
}

extern "C" int q4_gemm(int M, int N, int K, const float* x, const uint8_t* qw,
                       const float* sc, float* y) {
  if (M < 1 || N < 1 || K < 128 || K % 128) return 0;
  for (int m = 0; m < M; m += 8) {
    int mb = M - m < 8 ? M - m : 8;
    table[mb](N, K, x + (size_t)m * K, qw, sc, y + (size_t)m * N, N);
  }
  return 1;
}

// One projection of up to 8 rows: optional 128-block rotation of x (row stride
// ldx) into scratch, the product, then y += bias as torch adds it.
extern "C" int q4_linear(int M, int N, int K, const float* x, long ldx,
                         int rotate, const uint8_t* qw, const float* sc,
                         const float* bias, float* y) {
  if (M < 1 || M > 8 || N < 1 || K < 128 || K % 128 || ldx < K) return 0;
  static thread_local float* buf = nullptr;
  static thread_local size_t cap = 0;
  const size_t need = (size_t)M * K;
  const float* rows = x;
  int ld = (int)ldx;
  if (rotate || ldx != K) {
    if (cap < need) {
      free(buf);
      buf = (float*)aligned_alloc(64, ((need * sizeof(float) + 63) / 64) * 64);
      cap = buf ? need : 0;
      if (!buf) return 0;
    }
    for (int m = 0; m < M; ++m) {
      const float* src = x + (size_t)m * ldx;
      float* dst = buf + (size_t)m * K;
      if (rotate)
        hadamard(1, K, src, dst);
      else
        for (int k = 0; k < K; ++k) dst[k] = src[k];
    }
    rows = buf;
    ld = K;
  }
  (void)ld;
  table[M](N, K, rows, qw, sc, y, N);
  if (bias)
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) y[(size_t)m * N + n] += bias[n];
  return 1;
}

// Attention for one query row per batch and head, as in a decoding step:
// out[b][h] = softmax(scale * q[b][h] . k[b][g][t] over unmasked t) . v[b][g][t]
// with g = h / (H / Hkv). Rows are D floats, D % 16 == 0 and D <= 256. Strides are
// in floats: q (b, h); k and v (b, head, t). mask is null or bytes with strides
// (b, t), nonzero where a key takes part. out is contiguous [B][H][D]. A row with
// no unmasked key is zero. Scores and sums are FP32; the softmax subtracts the
// maximum score before exp.
extern "C" int attn_decode(int B, int H, int Hkv, int T, int D, const float* q,
                           long qb, long qh, const float* k, long kb, long kh,
                           long kt, const float* v, long vb, long vh, long vt,
                           const uint8_t* mask, long mb, long mt, float scale,
                           float* out) {
  if (B < 1 || H < 1 || Hkv < 1 || H % Hkv || T < 0 || D % 16 || D > 256) return 0;
  static thread_local float* s = nullptr;
  static thread_local int cap = 0;
  if (cap < T + 16) {
    free(s);
    cap = T + 16;
    s = static_cast<float*>(aligned_alloc(64, (size_t)cap * sizeof(float)));
    if (!s) {
      cap = 0;
      return 0;
    }
  }
  const int nd = D / 16, rep = H / Hkv;
  for (int b = 0; b < B; ++b)
    for (int h = 0; h < H; ++h) {
      const float* qr = q + b * qb + h * qh;
      const float* kr = k + b * kb + (h / rep) * kh;
      const float* vr = v + b * vb + (h / rep) * vh;
      const uint8_t* mr = mask ? mask + b * mb : nullptr;
      __m512 qv[16];
      for (int j = 0; j < nd; ++j) qv[j] = _mm512_loadu_ps(qr + 16 * j);
      // Scores of four keys at a time, so their sums do not wait on one another.
      int t = 0;
      for (; t + 4 <= T; t += 4) {
        const float* k0 = kr + t * kt;
        __m512 a[4];
        for (int i = 0; i < 4; ++i) a[i] = _mm512_mul_ps(qv[0], _mm512_loadu_ps(k0 + i * kt));
        for (int j = 1; j < nd; ++j)
          for (int i = 0; i < 4; ++i)
            a[i] = _mm512_fmadd_ps(qv[j], _mm512_loadu_ps(k0 + i * kt + 16 * j), a[i]);
        for (int i = 0; i < 4; ++i) s[t + i] = _mm512_reduce_add_ps(a[i]) * scale;
      }
      for (; t < T; ++t) {
        const float* k0 = kr + t * kt;
        __m512 a = _mm512_mul_ps(qv[0], _mm512_loadu_ps(k0));
        for (int j = 1; j < nd; ++j) a = _mm512_fmadd_ps(qv[j], _mm512_loadu_ps(k0 + 16 * j), a);
        s[t] = _mm512_reduce_add_ps(a) * scale;
      }
      float best = -INFINITY;
      int live = 0;
      for (t = 0; t < T; ++t) {
        if (mr && !mr[t * mt]) {
          s[t] = -INFINITY;
          continue;
        }
        best = s[t] > best ? s[t] : best;
        ++live;
      }
      float* o = out + ((size_t)b * H + h) * D;
      if (!live) {
        for (int j = 0; j < nd; ++j) _mm512_storeu_ps(o + 16 * j, _mm512_setzero_ps());
        continue;
      }
      // exp(score - max) in blocks of 16; masked keys get 0.
      const __m512 mx = _mm512_set1_ps(best);
      __m512 sum = _mm512_setzero_ps();
      for (int t = 0; t < T; t += 16) {
        const __mmask16 in = T - t >= 16 ? (__mmask16)0xffff : (__mmask16)((1u << (T - t)) - 1);
        const __m512 x = _mm512_maskz_loadu_ps(in, s + t);
        // Keep masked keys out of exp, whose range reduction turns -inf into NaN.
        const __mmask16 use = in & _mm512_cmp_ps_mask(x, _mm512_set1_ps(-INFINITY), _CMP_NEQ_OQ);
        const __m512 e = skim::exp_ps(_mm512_sub_ps(_mm512_maskz_mov_ps(use, x), mx));
        const __m512 p = _mm512_maskz_mov_ps(use, e);
        _mm512_storeu_ps(s + t, p);
        sum = _mm512_add_ps(sum, p);
      }
      __m512 acc[16];
      for (int j = 0; j < nd; ++j) acc[j] = _mm512_setzero_ps();
      for (int t = 0; t < T; ++t) {
        if (s[t] == 0.0f) continue;
        const __m512 p = _mm512_set1_ps(s[t]);
        const float* vt_ = vr + t * vt;
        for (int j = 0; j < nd; ++j) acc[j] = _mm512_fmadd_ps(p, _mm512_loadu_ps(vt_ + 16 * j), acc[j]);
      }
      const __m512 total = _mm512_set1_ps(_mm512_reduce_add_ps(sum));
      for (int j = 0; j < nd; ++j) _mm512_storeu_ps(o + 16 * j, _mm512_div_ps(acc[j], total));
    }
  return 1;
}

// Decoder products on 8-bit dot products (AVX-512 VNNI) for up to 8 rows.
//
// Each input row x is a 30-bit fixed-point integer X = round(x * 2^F), with F set by
// the row's largest magnitude, held as four balanced signed digits d_l in [-128, 127]
// with X = sum_l 256^l d_l. The weights are the release's unsigned nibbles q, so
// sum_k X_k (q_k - 8) over a 128-input group is
//   sum_l 256^l (sum_k d_lk q_k - 8 sum_k d_lk),
// each inner sum exact in 32-bit integers. The four sums are combined in FP32, scaled
// by the group's scale and 2^-F, and added up over groups in FP32. Rounding X costs at
// most 2^-31 of the row's largest magnitude per input.
//
// Packed weights, per 16 outputs and group: 16 vectors of 64 bytes. Byte 4i + c of
// vector j holds input 8j + c of output i in its low nibble and input 8j + 4 + c in
// its high nibble. Scales: FP32 [N/16][K/128][16].
#define SKIM_VNNI __attribute__((target("avx512f,avx512bw,avx512vnni")))

namespace {

struct Digits {
  // [K/8][M][4][8]: the eight digits of one row and digit level for inputs 8j to
  // 8j + 7, all rows and levels of one j side by side.
  int8_t* d = nullptr;
  int32_t* sum = nullptr;  // [M][4][K/128]
  float* unit = nullptr;   // [M]: 2^-F
  size_t cap = 0;
};

// Digits of M rows of width K. Returns 0 for a row that is not finite.
SKIM_VNNI int digits(int M, int K, const float* x, long ldx, Digits& t) {
  const int G = K / 128;
  const size_t need = (size_t)M * 4 * K;
  if (t.cap < need) {
    free(t.d);
    free(t.sum);
    free(t.unit);
    t.d = static_cast<int8_t*>(aligned_alloc(64, ((need + 63) / 64) * 64));
    t.sum = static_cast<int32_t*>(aligned_alloc(64, ((size_t)M * 4 * G * 4 + 63) / 64 * 64 + 64 * 8));
    t.unit = static_cast<float*>(aligned_alloc(64, 64));
    t.cap = t.d && t.sum && t.unit ? need : 0;
    if (!t.cap) return 0;
  }
  for (int m = 0; m < M; ++m) {
    const float* r = x + m * ldx;
    __m512 big = _mm512_setzero_ps();
    for (int k = 0; k < K; k += 16) big = _mm512_max_ps(big, _mm512_abs_ps(_mm512_loadu_ps(r + k)));
    const float top = _mm512_reduce_max_ps(big);
    if (!(top <= 3.4e38f)) return 0;
    // F = 29 - floor(log2(top)) keeps |X| below 2^30.
    const int F = top > 0 ? 29 - ilogbf(top) : 0;
    t.unit[m] = ldexpf(1.0f, -F);
    const __m512 f = _mm512_set1_ps((float)F);
    const __m512i half = _mm512_set1_epi32(128), byte = _mm512_set1_epi32(255);
    for (int g = 0; g < G; ++g) {
      __m512i s[4] = {_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
                      _mm512_setzero_si512()};
      for (int k = g * 128; k < g * 128 + 128; k += 16) {
        __m512i X = _mm512_cvt_roundps_epi32(_mm512_scalef_ps(_mm512_loadu_ps(r + k), f),
                                             _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        for (int l = 0; l < 4; ++l) {
          const __m512i d = _mm512_sub_epi32(_mm512_and_si512(_mm512_add_epi32(X, half), byte), half);
          X = _mm512_srai_epi32(_mm512_sub_epi32(X, d), 8);
          s[l] = _mm512_add_epi32(s[l], d);
          const __m128i b = _mm512_cvtepi32_epi8(d);
          int8_t* at = t.d + (((size_t)(k / 8) * M + m) * 4 + l) * 8;
          _mm_storel_epi64(reinterpret_cast<__m128i*>(at), b);
          _mm_storel_epi64(reinterpret_cast<__m128i*>(at + (size_t)M * 32),
                           _mm_unpackhi_epi64(b, b));
        }
      }
      for (int l = 0; l < 4; ++l) t.sum[((size_t)m * 4 + l) * G + g] = _mm512_reduce_add_epi32(s[l]);
    }
  }
  return 1;
}

// Rows r0 to r0 + R of one 16-output block and group, added to acc.
template <int R>
SKIM_VNNI inline void vnni_group(int M, int G, int g, int r0, const uint8_t* w,
                                 const Digits& t, const float* s, __m512* acc) {
  const __m512i low = _mm512_set1_epi8(15);
  __m512i a[R][4];
  for (int r = 0; r < R; ++r)
    for (int l = 0; l < 4; ++l)
      a[r][l] = _mm512_set1_epi32(-8 * t.sum[((size_t)(r0 + r) * 4 + l) * G + g]);
  const int8_t* d0 = t.d + ((size_t)g * 16 * M + r0) * 32;
#pragma GCC unroll 16
  for (int j = 0; j < 16; ++j) {
    const __m512i v = _mm512_loadu_si512(w + 64 * j);
    const __m512i w0 = _mm512_and_si512(v, low);
    const __m512i w1 = _mm512_and_si512(_mm512_srli_epi16(v, 4), low);
    const int8_t* dj = d0 + (size_t)j * M * 32;
    for (int r = 0; r < R; ++r)
      for (int l = 0; l < 4; ++l) {
        const int8_t* d = dj + (r * 4 + l) * 8;
        a[r][l] = _mm512_dpbusd_epi32(a[r][l], w0, _mm512_broadcastd_epi32(_mm_loadu_si32(d)));
        a[r][l] = _mm512_dpbusd_epi32(a[r][l], w1, _mm512_broadcastd_epi32(_mm_loadu_si32(d + 4)));
      }
  }
  const __m512 sv = _mm512_loadu_ps(s);
  for (int r = 0; r < R; ++r) {
    // Exact in 32 bits: 256 d3 + d2 and 256 d1 + d0 sums.
    const __m512i hi = _mm512_add_epi32(_mm512_slli_epi32(a[r][3], 8), a[r][2]);
    const __m512i lo = _mm512_add_epi32(_mm512_slli_epi32(a[r][1], 8), a[r][0]);
    const __m512 v = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hi), _mm512_set1_ps(65536.0f),
                                     _mm512_cvtepi32_ps(lo));
    acc[r] = _mm512_fmadd_ps(v, _mm512_mul_ps(sv, _mm512_set1_ps(t.unit[r0 + r])), acc[r]);
  }
}

template <int R>
SKIM_VNNI void vnni_rows(int M, int N, int K, int r0, const uint8_t* qw, const float* sc,
                         const Digits& t, const float* bias, float* y) {
  const int G = K / 128;
  for (int nb = 0; nb < N / 16; ++nb) {
    __m512 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = _mm512_setzero_ps();
    const uint8_t* w = qw + (size_t)nb * G * 1024;
    const float* s = sc + (size_t)nb * G * 16;
    for (int g = 0; g < G; ++g) {
      for (int p = 0; p < 1024; p += 64)
        _mm_prefetch(reinterpret_cast<const char*>(w + g * 1024 + kAhead + p), _MM_HINT_T0);
      vnni_group<R>(M, G, g, r0, w + g * 1024, t, s + g * 16, acc);
    }
    for (int r = 0; r < R; ++r) {
      __m512 v = acc[r];
      if (bias) v = _mm512_add_ps(v, _mm512_loadu_ps(bias + nb * 16));
      _mm512_storeu_ps(y + (size_t)(r0 + r) * N + nb * 16, v);
    }
  }
}

typedef void (*VnniFn)(int, int, int, int, const uint8_t*, const float*, const Digits&,
                       const float*, float*);
const VnniFn vnni_table[5] = {nullptr, vnni_rows<1>, vnni_rows<2>, vnni_rows<3>, vnni_rows<4>};

}  // namespace

// y[M,N] = x * W^T + bias for M <= 8 rows of x (row stride ldx), rotated first in
// 128-wide blocks if `rotate`. N % 16 == 0. Returns 0 if a row is not finite, and
// the caller then uses q4_linear.
extern "C" SKIM_VNNI int q4_vnni(int M, int N, int K, const float* x, long ldx, int rotate,
                       const uint8_t* qw, const float* sc, const float* bias, float* y) {
  if (M < 1 || M > 8 || N < 16 || N % 16 || K < 128 || K % 128 || ldx < K) return 0;
  static thread_local Digits t;
  static thread_local float* buf = nullptr;
  static thread_local size_t cap = 0;
  const float* rows = x;
  long ld = ldx;
  if (rotate) {
    const size_t need = (size_t)M * K;
    if (cap < need) {
      free(buf);
      buf = static_cast<float*>(aligned_alloc(64, ((need * sizeof(float) + 63) / 64) * 64));
      cap = buf ? need : 0;
      if (!buf) return 0;
    }
    for (int m = 0; m < M; ++m) hadamard(1, K, x + (size_t)m * ldx, buf + (size_t)m * K);
    rows = buf;
    ld = K;
  }
  if (!digits(M, K, rows, ld, t)) return 0;
  for (int r0 = 0; r0 < M; r0 += 4) {
    const int R = M - r0 < 4 ? M - r0 : 4;
    vnni_table[R](M, N, K, r0, qw, sc, t, bias, y);
  }
  return 1;
}

// RMS norm over each of M rows of D values (rows ldx apart), as torch computes it:
// the mean of squares is their sum divided by D, then out = w * (x * (1 / sqrt(mean +
// eps))). out holds M contiguous rows.
extern "C" int rms_rows(int M, int D, const float* x, long ldx, const float* w, float eps,
                        float* out) {
  if (M < 0 || D < 16 || D % 16 || ldx < D) return 0;
  for (int m = 0; m < M; ++m) {
    const float* r = x + (size_t)m * ldx;
    float* o = out + (size_t)m * D;
    __m512 sq = _mm512_setzero_ps();
    for (int i = 0; i < D; i += 16) {
      const __m512 v = _mm512_loadu_ps(r + i);
      sq = _mm512_add_ps(sq, _mm512_mul_ps(v, v));
    }
    const float mean = _mm512_reduce_add_ps(sq) / (float)D;
    const __m512 inv = _mm512_set1_ps(1.0f / sqrtf(mean + eps));
    for (int i = 0; i < D; i += 16)
      _mm512_storeu_ps(o + i, _mm512_mul_ps(_mm512_loadu_ps(w + i),
                                            _mm512_mul_ps(_mm512_loadu_ps(r + i), inv)));
  }
  return 1;
}

// Attention heads from one product's rows: x holds B * T rows of ldx values, with H
// query heads at column 0, then Hkv key heads, then Hkv value heads, D values each.
// Each query and key head gets an RMS norm over its D values (weights qw, kw), then
// the rotary embedding y = x * cos + rotate_half(x) * sin, with cos and sin rows of
// D values for batch item b at b * cs + t * D (cs = 0 shares one table). Values are
// copied. Outputs are q [B][H][T][D] and k, v [B][Hkv][T][D], the layout attention
// reads. The norm follows torch: the mean of squares is their sum divided by D, then
// x * (1 / sqrt(mean + eps)) * weight.
extern "C" int attn_heads(int B, int T, int H, int Hkv, int D, const float* x, long ldx,
                          const float* qw, const float* kw, float eps, const float* cos,
                          const float* sin, long cs, float* q, float* k, float* v) {
  if (D % 32 || D > 256 || T < 1 || H < 1 || Hkv < 1 || ldx < (long)(H + 2 * Hkv) * D)
    return 0;
  const int n = D / 16, half = n / 2;
  const __m512i sign = _mm512_set1_epi32(INT32_MIN);
  for (int b = 0; b < B; ++b)
    for (int t = 0; t < T; ++t) {
      const float* r = x + ((size_t)b * T + t) * ldx;
      const float* c = cos + (size_t)b * cs + (size_t)t * D;
      const float* s = sin + (size_t)b * cs + (size_t)t * D;
      for (int h = 0; h < H + Hkv; ++h) {
        const bool query = h < H;
        const int head = query ? h : h - H, heads = query ? H : Hkv;
        const float* src = r + (size_t)h * D;
        const float* w = query ? qw : kw;
        float* dst = (query ? q : k) + (((size_t)b * heads + head) * T + t) * D;
        __m512 e[16];
        __m512 sq = _mm512_setzero_ps();
        for (int i = 0; i < n; ++i) {
          e[i] = _mm512_loadu_ps(src + 16 * i);
          sq = _mm512_add_ps(sq, _mm512_mul_ps(e[i], e[i]));
        }
        const float mean = _mm512_reduce_add_ps(sq) / (float)D;
        const __m512 inv = _mm512_set1_ps(1.0f / sqrtf(mean + eps));
        for (int i = 0; i < n; ++i)
          e[i] = _mm512_mul_ps(_mm512_loadu_ps(w + 16 * i), _mm512_mul_ps(e[i], inv));
        for (int i = 0; i < n; ++i) {
          const __m512 rot =
              i < half ? _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(e[i + half]), sign))
                       : e[i - half];
          _mm512_storeu_ps(dst + 16 * i,
                           _mm512_add_ps(_mm512_mul_ps(e[i], _mm512_loadu_ps(c + 16 * i)),
                                         _mm512_mul_ps(rot, _mm512_loadu_ps(s + 16 * i))));
        }
      }
      for (int h = 0; h < Hkv; ++h)
        memcpy(v + (((size_t)b * Hkv + h) * T + t) * D, r + (size_t)(H + Hkv + h) * D,
               sizeof(float) * (size_t)D);
    }
  return 1;
}
