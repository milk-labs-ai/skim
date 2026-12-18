// Skim CPU decoder kernel: y[M,N] = x[M,K] * W[N,K]^T for small M.
// W is the release's symmetric 4-bit weight, (q - 8) * scale with one FP16 scale
// per 128 inputs, reconstructed exactly in FP32 registers. Products and sums are FP32.
// Packed layout per output row and group: byte j holds input j (low nibble) and
// input 64 + j (high nibble).
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>

#include "fwht.h"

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
