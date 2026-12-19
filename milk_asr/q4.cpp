// Skim CPU decoder kernel: y[M,N] = x[M,K] * W[N,K]^T for small M.
// W is the release's symmetric 4-bit weight, (q - 8) * scale with one FP16 scale
// per 128 inputs, reconstructed exactly in FP32 registers. Products and sums are FP32.
// Packed layout per output row and group: byte j holds input j (low nibble) and
// input 64 + j (high nibble).
#include <immintrin.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>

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
