// Skim CPU encoder kernel: C[M,N] = bias + sum over (i, j) of A_i[M,K] * B_j[K,N]
// with AMX. A_i are BF16 limbs of FP32 activations and B_j are BF16 parts of the
// release's weights, which split exactly. Each product is exact in FP32 and tiles
// accumulate in FP32, so the result tracks an FP32 matrix product.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "fwht.h"
#include "vmath.h"

namespace {

struct alignas(64) Config {
  uint8_t palette;
  uint8_t start;
  uint8_t pad[14];
  uint16_t colsb[16];
  uint8_t rows[16];
};

void configure() {
  Config c;
  memset(&c, 0, sizeof c);
  c.palette = 1;
  for (int t = 0; t < 8; ++t) {
    c.rows[t] = 16;
    c.colsb[t] = 64;
  }
  _tile_loadconfig(&c);
}

// Round to nearest even BF16 and back.
inline __m256i bf16(__m512 v) { return (__m256i)_mm512_cvtneps_pbh(v); }
inline __m512 widen(__m256i h) {
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
}

// Store 16 values as limbs of a tile-blocked plane set.
inline void limbs_out(__m512 r, int limbs, size_t plane, uint16_t* at) {
  for (int l = 0; l < limbs; ++l) {
    __m256i v = bf16(r);
    _mm256_storeu_si256((__m256i*)(at + l * plane), v);
    r = _mm512_sub_ps(r, widen(v));
  }
}

}  // namespace

extern "C" int amx_init() {
  // Linux requires each process to request the tile data state.
  long r = syscall(SYS_arch_prctl, 0x1023, 18);
  return r == 0;
}

// x: M rows of K FP32 values, row stride ldx. Optionally rotates each 128-value
// block, then writes limbs planes, each tile-blocked as [Mp/16][K/32][16][32] BF16
// so that every 16 x 32 tile is contiguous. Rows past M are zero.
extern "C" int amx_prep(int M, int Mp, int K, long ldx, int rotate, int limbs,
                        const float* x, uint16_t* out) {
  if (Mp % 16 || Mp < M || K % 32 || (rotate && K % 128)) return 0;
  const size_t plane = (size_t)Mp * K;
  const int step = rotate ? 128 : 32;
  for (int m = 0; m < Mp; ++m) {
    const size_t row = (size_t)(m / 16) * 16 * K + (size_t)(m % 16) * 32;
    for (int k = 0; k < K; k += step) {
      __m512 v[8];
      const int n = step / 16;
      for (int j = 0; j < n; ++j)
        v[j] = m < M ? _mm512_loadu_ps(x + m * ldx + k + 16 * j)
                     : _mm512_setzero_ps();
      if (rotate && m < M) skim::rotate128(v);
      for (int j = 0; j < n; ++j) {
        const int kk = k + 16 * j;
        limbs_out(v[j], limbs, plane,
                  out + row + (size_t)(kk / 32) * 512 + (kk % 32));
      }
    }
  }
  return 1;
}

// amx_prep with the layer before the product folded in. mode 1: RMS norm of each
// row, weight * (x * rsqrt(mean(x * x) + eps)), as torch computes it but for the
// order of the mean's sum. mode 2: SiLU(x) * y for row x and y = x + K, so ldx is at
// least 2K.
extern "C" int amx_prep_ex(int M, int Mp, int K, long ldx, int rotate, int mode,
                           int limbs, const float* x, const float* w, float eps,
                           uint16_t* out) {
  if (Mp % 16 || Mp < M || K % 32 || (rotate && K % 128) || mode < 0 || mode > 2 ||
      limbs < 1 || limbs > 3)
    return 0;
  if (mode == 1 && (K % 64 || !w)) return 0;
  const size_t plane = (size_t)Mp * K;
  const int step = rotate ? 128 : 32;
  for (int m = 0; m < Mp; ++m) {
    const size_t row = (size_t)(m / 16) * 16 * K + (size_t)(m % 16) * 32;
    const float* xr = x + m * ldx;
    __m512 r = _mm512_set1_ps(1.0f);
    if (mode == 1 && m < M) {
      __m512 a[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
                     _mm512_setzero_ps()};
      for (int k = 0; k < K; k += 64)
        for (int j = 0; j < 4; ++j) {
          const __m512 v = _mm512_loadu_ps(xr + k + 16 * j);
          a[j] = _mm512_add_ps(a[j], _mm512_mul_ps(v, v));
        }
      const float sum = _mm512_reduce_add_ps(
          _mm512_add_ps(_mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3])));
      const float var = sum / (float)K;
      // torch's vectorized rsqrt: 1 / sqrt, each correctly rounded.
      const __m512 d = _mm512_sqrt_ps(_mm512_set1_ps(var + eps));
      r = _mm512_div_ps(_mm512_set1_ps(1.0f), d);
    }
    for (int k = 0; k < K; k += step) {
      __m512 v[8];
      const int n = step / 16;
      for (int j = 0; j < n; ++j) {
        const int kk = k + 16 * j;
        if (m >= M) {
          v[j] = _mm512_setzero_ps();
        } else if (mode == 1) {
          v[j] = _mm512_mul_ps(_mm512_loadu_ps(w + kk),
                               _mm512_mul_ps(_mm512_loadu_ps(xr + kk), r));
        } else if (mode == 2) {
          v[j] = _mm512_mul_ps(skim::silu_ps(_mm512_loadu_ps(xr + kk)),
                               _mm512_loadu_ps(xr + K + kk));
        } else {
          v[j] = _mm512_loadu_ps(xr + kk);
        }
      }
      if (rotate && m < M) skim::rotate128(v);
      for (int j = 0; j < n; ++j) {
        const int kk = k + 16 * j;
        limbs_out(v[j], limbs, plane, out + row + (size_t)(kk / 32) * 512 + (kk % 32));
      }
    }
  }
  return 1;
}

// A: limbs planes of Mp x K BF16 (Mp multiple of 16), from amx_prep.
// B: parts planes, each blocked as [N/16][K/2][16][2] BF16.
// pairs: npairs (limb, part) entries, ordered to reuse loaded tiles.
// bias: N FP32 values or null. C: Mp x N FP32, overwritten.
// K and M are processed in chunks so that the operands stay in L2.
extern "C" int amx_gemm(int Mp, int N, int K, const uint16_t* A,
                        const uint16_t* B, int npairs, const uint8_t* pairs,
                        const float* bias, float* C, int kc, int mc) {
  if (Mp % 16 || N % 32 || K % 32 || kc % 32 || kc < 32 || mc % 32 || mc < 32)
    return 0;
  if (kc > K) kc = K;
  configure();
  const size_t aplane = (size_t)Mp * K, bplane = (size_t)N * K;
  const int ldc = N * 4;
  for (int m0 = 0; m0 < Mp; m0 += mc) {
    const int m1 = m0 + mc < Mp ? m0 + mc : Mp;
    for (int k0 = 0; k0 < K; k0 += kc) {
      const int k1 = k0 + kc < K ? k0 + kc : K;
      for (int n = 0; n < N; n += 32) {
        const uint16_t* b0 = B + (size_t)(n / 16) * K * 16;
        const uint16_t* b1 = b0 + (size_t)K * 16;
        int m = m0;
        for (; m + 32 <= m1; m += 32) {
          float* c = C + (size_t)m * N + n;
          if (k0 > 0) {
            _tile_loadd(0, c, ldc);
            _tile_loadd(1, c + 16, ldc);
            _tile_loadd(2, c + 16 * (size_t)N, ldc);
            _tile_loadd(3, c + 16 * (size_t)N + 16, ldc);
          } else if (bias) {
            // A zero stride repeats the bias row in all 16 tile rows.
            _tile_loadd(0, bias + n, 0);
            _tile_loadd(1, bias + n + 16, 0);
            _tile_loadd(2, bias + n, 0);
            _tile_loadd(3, bias + n + 16, 0);
          } else {
            _tile_zero(0);
            _tile_zero(1);
            _tile_zero(2);
            _tile_zero(3);
          }
          for (int k = k0; k < k1; k += 32) {
            int la = -1, lb = -1;
            for (int p = 0; p < npairs; ++p) {
              int i = pairs[2 * p], j = pairs[2 * p + 1];
              if (i != la) {
                const uint16_t* a =
                    A + i * aplane + (size_t)m * K + (size_t)k * 16;
                _tile_loadd(4, a, 64);
                _tile_loadd(5, a + 16 * (size_t)K, 64);
                la = i;
              }
              if (j != lb) {
                _tile_loadd(6, b0 + j * bplane + (size_t)k * 16, 64);
                _tile_loadd(7, b1 + j * bplane + (size_t)k * 16, 64);
                lb = j;
              }
              _tile_dpbf16ps(0, 4, 6);
              _tile_dpbf16ps(1, 4, 7);
              _tile_dpbf16ps(2, 5, 6);
              _tile_dpbf16ps(3, 5, 7);
            }
          }
          _tile_stored(0, c, ldc);
          _tile_stored(1, c + 16, ldc);
          _tile_stored(2, c + 16 * (size_t)N, ldc);
          _tile_stored(3, c + 16 * (size_t)N + 16, ldc);
        }
        if (m < m1) {
          float* c = C + (size_t)m * N + n;
          if (k0 > 0) {
            _tile_loadd(0, c, ldc);
            _tile_loadd(1, c + 16, ldc);
          } else if (bias) {
            _tile_loadd(0, bias + n, 0);
            _tile_loadd(1, bias + n + 16, 0);
          } else {
            _tile_zero(0);
            _tile_zero(1);
          }
          for (int k = k0; k < k1; k += 32) {
            int la = -1, lb = -1;
            for (int p = 0; p < npairs; ++p) {
              int i = pairs[2 * p], j = pairs[2 * p + 1];
              if (i != la) {
                _tile_loadd(4, A + i * aplane + (size_t)m * K + (size_t)k * 16,
                            64);
                la = i;
              }
              if (j != lb) {
                _tile_loadd(6, b0 + j * bplane + (size_t)k * 16, 64);
                _tile_loadd(7, b1 + j * bplane + (size_t)k * 16, 64);
                lb = j;
              }
              _tile_dpbf16ps(0, 4, 6);
              _tile_dpbf16ps(1, 4, 7);
            }
          }
          _tile_stored(0, c, ldc);
          _tile_stored(1, c + 16, ldc);
        }
      }
    }
  }
  _tile_release();
  return 1;
}

namespace {

// One group of one 16- or 32-row by 32-column block, added to C, from the first L
// limbs of the activations.
// tiles: the group's eight B tiles for these 32 columns, four k steps of each half.
// Also issues `ahead` L2 prefetches from *pf, up to end, between its k steps.
template <int MB, int L>
inline void qgroup(int K, int N, int n, int m, int g, const uint16_t* A,
                   size_t aplane, const uint16_t* tiles, const float* S,
                   const float* bias, float* c, size_t ldc, const char*& pf,
                   const char* end, int ahead) {
  alignas(64) float t[2 * MB][16][16];
  const uint16_t* b0 = tiles;
  const uint16_t* b1 = tiles + 4 * 512;
  _tile_zero(0);
  _tile_zero(1);
  if (MB == 2) {
    _tile_zero(2);
    _tile_zero(3);
  }
  for (int k = 128 * g; k < 128 * g + 128; k += 32) {
    for (int i = 0; i < ahead && pf < end; ++i, pf += 64) _mm_prefetch(pf, _MM_HINT_T1);
    _tile_loadd(6, b0 + (k & 127) * 16, 64);
    _tile_loadd(7, b1 + (k & 127) * 16, 64);
    for (int l = 0; l < L; ++l) {
      const uint16_t* a = A + l * aplane + (size_t)m * K + (size_t)k * 16;
      _tile_loadd(4, a, 64);
      if (MB == 2) _tile_loadd(5, a + 16 * (size_t)K, 64);
      _tile_dpbf16ps(0, 4, 6);
      _tile_dpbf16ps(1, 4, 7);
      if (MB == 2) {
        _tile_dpbf16ps(2, 5, 6);
        _tile_dpbf16ps(3, 5, 7);
      }
    }
  }
  _tile_stored(0, t[0], 64);
  _tile_stored(1, t[1], 64);
  if (MB == 2) {
    _tile_stored(2, t[2], 64);
    _tile_stored(3, t[3], 64);
  }
  const __m512 s[2] = {_mm512_loadu_ps(S + (size_t)g * N + n),
                       _mm512_loadu_ps(S + (size_t)g * N + n + 16)};
  __m512 b[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
  if (g == 0 && bias) {
    b[0] = _mm512_loadu_ps(bias + n);
    b[1] = _mm512_loadu_ps(bias + n + 16);
  }
  for (int h = 0; h < MB; ++h)
    for (int r = 0; r < 16; ++r)
      for (int j = 0; j < 2; ++j) {
        float* at = c + (size_t)(16 * h + r) * ldc + 16 * j;
        __m512 prior = g == 0 ? b[j] : _mm512_loadu_ps(at);
        _mm512_storeu_ps(at, _mm512_fmadd_ps(_mm512_load_ps(t[2 * h + j][r]),
                                             s[j], prior));
      }
}

}  // namespace

// C[Mp,N] = bias + A * W^T for 4-bit release weights W = (q - 8) * S, group 128.
// B holds the integers q - 8 as BF16, so a single part is exact and each tile
// product needs only the three activation limbs. B is stored in chunks of nc
// columns (the last may be narrower), each chunk [K/128][16-column block][K step
// of 32][16][2] in the order the kernel reads it, so the first pass over a chunk
// streams it from memory. Tiles sum
// one 128-wide group exactly up to FP32 accumulation, then each column's sum is
// scaled by its FP32 scale and added to C. S: FP32 [K/128][N].
// For each row block and group, the activation tiles stay in L1 while the columns
// of an nc-wide chunk pass over them. A holds `limbs` planes, three for FP32-level
// accuracy or two for a 16-bit significand.
template <int L>
int gemm_q(int Mp, int N, int K, const uint16_t* A, const uint16_t* B, const float* S,
           const float* bias, float* C, int nc) {
  configure();
  const size_t aplane = (size_t)Mp * K;
  for (int n0 = 0; n0 < N; n0 += nc) {
    const int n1 = n0 + nc < N ? n0 + nc : N;
    const uint16_t* chunk = B + (size_t)n0 * K;
    // One group of the chunk: (n1 - n0) / 16 blocks of four 512-element tiles.
    const size_t gsize = (size_t)(n1 - n0) * 128;
    // Spread prefetches of the next chunk into L2 over this chunk's k steps, so the
    // first pass over it does not wait on memory.
    const int n2 = n1 + nc < N ? n1 + nc : N;
    const char* pf = reinterpret_cast<const char*>(B + (size_t)n1 * K);
    const char* end = pf + (size_t)(n2 - n1) * K * 2;
    const long steps = (long)((Mp + 31) / 32) * (K / 32) * ((n1 - n0) / 32);
    const int ahead = (int)(((long)(n2 - n1) * K * 2 / 64 + steps - 1) / steps);
    int m = 0;
    for (; m + 32 <= Mp; m += 32)
      for (int g = 0; g < K / 128; ++g)
        for (int n = n0; n < n1; n += 32)
          qgroup<2, L>(K, N, n, m, g, A, aplane,
                       chunk + g * gsize + (size_t)(n - n0) * 128, S, bias,
                       C + (size_t)m * N + n, N, pf, end, ahead);
    if (m < Mp)
      for (int g = 0; g < K / 128; ++g)
        for (int n = n0; n < n1; n += 32)
          qgroup<1, L>(K, N, n, m, g, A, aplane,
                       chunk + g * gsize + (size_t)(n - n0) * 128, S, bias,
                       C + (size_t)m * N + n, N, pf, end, ahead);
  }
  _tile_release();
  return 1;
}

extern "C" int amx_gemm_q(int Mp, int N, int K, const uint16_t* A,
                           const uint16_t* B, const float* S, const float* bias,
                           float* C, int nc, int limbs) {
  if (Mp % 16 || N % 32 || K % 128 || nc % 32 || nc < 32) return 0;
  if (limbs == 3) return gemm_q<3>(Mp, N, K, A, B, S, bias, C, nc);
  if (limbs == 2) return gemm_q<2>(Mp, N, K, A, B, S, bias, C, nc);
  return 0;
}

// The SwiGLU feed-forward's first product, written straight into the limbs of the
// second: out = limbs of SiLU(gate) * up for the M valid rows, rotated in 128-wide
// blocks if `rotate`, and zero for rows M to Mp, as amx_prep_ex mode 2 makes them.
// B, S and bias hold the gate and up columns interleaved in 16-column blocks (gate
// block i at columns 32i, up block i at 32i + 16), so N is twice the SwiGLU width
// W and out holds `out_limbs` planes of Mp x W. Each 32-row block of an nc-wide
// chunk sums its groups in a local buffer instead of in an Mp x N output. A holds
// L limbs, as for amx_gemm_q.
template <int L>
int gemm_q_swiglu(int M, int Mp, int N, int K, const uint16_t* A, const uint16_t* B,
                  const float* S, const float* bias, int rotate, uint16_t* out, int nc,
                  int out_limbs) {
  configure();
  const int W = N / 2;
  const size_t aplane = (size_t)Mp * K, oplane = (size_t)Mp * W;
  static thread_local float* acc = nullptr;
  static thread_local int acc_cols = 0;
  // Rows one cache line longer than the chunk: with rows of exactly nc floats, the
  // rows of a 32 x 32 block share a few L1 sets and its epilogue misses.
  const int lda = nc + 16;
  if (acc_cols < nc) {
    free(acc);
    acc = static_cast<float*>(aligned_alloc(64, (size_t)32 * lda * sizeof(float)));
    acc_cols = acc ? nc : 0;
    if (!acc) return 0;
  }
  for (int n0 = 0; n0 < N; n0 += nc) {
    const int n1 = n0 + nc < N ? n0 + nc : N;
    const uint16_t* chunk = B + (size_t)n0 * K;
    const size_t gsize = (size_t)(n1 - n0) * 128;
    const int n2 = n1 + nc < N ? n1 + nc : N;
    const char* pf = reinterpret_cast<const char*>(B + (size_t)n1 * K);
    const char* end = pf + (size_t)(n2 - n1) * K * 2;
    const long steps = (long)((Mp + 31) / 32) * (K / 32) * ((n1 - n0) / 32);
    const int ahead = (int)(((long)(n2 - n1) * K * 2 / 64 + steps - 1) / steps);
    for (int m = 0; m < Mp; m += 32) {
      const int rows = Mp - m < 32 ? 16 : 32;
      for (int g = 0; g < K / 128; ++g)
        for (int n = n0; n < n1; n += 32) {
          const uint16_t* tiles = chunk + g * gsize + (size_t)(n - n0) * 128;
          if (rows == 32)
            qgroup<2, L>(K, N, n, m, g, A, aplane, tiles, S, bias, acc + (n - n0), lda,
                         pf, end, ahead);
          else
            qgroup<1, L>(K, N, n, m, g, A, aplane, tiles, S, bias, acc + (n - n0), lda,
                         pf, end, ahead);
        }
      for (int r = 0; r < rows; ++r) {
        const int row = m + r;
        const float* a = acc + (size_t)r * lda;
        uint16_t* o = out + (size_t)(row / 16) * 16 * W + (size_t)(row % 16) * 32;
        // 128 SwiGLU columns come from 8 interleaved column pairs.
        for (int p0 = 0; p0 < (n1 - n0) / 32; p0 += 8) {
          __m512 v[8];
          for (int j = 0; j < 8; ++j)
            v[j] = row < M ? _mm512_mul_ps(skim::silu_ps(_mm512_load_ps(a + 32 * (p0 + j))),
                                           _mm512_load_ps(a + 32 * (p0 + j) + 16))
                           : _mm512_setzero_ps();
          if (rotate && row < M) skim::rotate128(v);
          for (int j = 0; j < 8; ++j) {
            const int kk = (n0 / 32 + p0 + j) * 16;
            limbs_out(v[j], out_limbs, oplane, o + (size_t)(kk / 32) * 512 + (kk % 32));
          }
        }
      }
    }
  }
  _tile_release();
  return 1;
}

extern "C" int amx_gemm_q_swiglu(int M, int Mp, int N, int K, const uint16_t* A,
                                 const uint16_t* B, const float* S, const float* bias,
                                 int rotate, uint16_t* out, int nc, int limbs,
                                 int out_limbs) {
  if (Mp % 16 || Mp < M || N % 256 || K % 128 || nc % 256 || nc < 256 || out_limbs < 1 ||
      out_limbs > 3)
    return 0;
  if (limbs == 3)
    return gemm_q_swiglu<3>(M, Mp, N, K, A, B, S, bias, rotate, out, nc, out_limbs);
  if (limbs == 2)
    return gemm_q_swiglu<2>(M, Mp, N, K, A, B, S, bias, rotate, out, nc, out_limbs);
  return 0;
}

// Decoder products for up to 32 rows on AMX 8-bit tiles, from the 4-bit weights as
// q4_vnni packs them (q4.cpp): y = x * W^T + bias with W = (q - 8) * scale.
//
// Each row is a 30-bit fixed-point integer X = round(x * 2^F) in four balanced signed
// digits (see q4_vnni). Tile rows are (row, digit) pairs, so four rows fill a tile
// and one 8-bit tile product covers 64 inputs of 16 outputs for all four digits.
// The release nibbles are the unsigned tile operand: each 64-byte packed vector
// splits into two B tile rows. Group sums are exact in 32-bit integers, then
// combined and scaled in FP32 as in q4_vnni, which gives the same results.
namespace {

struct Rows8 {
  int8_t* d = nullptr;     // [Mp][4][K], Mp = 4 * ceil(M / 4) rows; padding is zero
  int32_t* sum = nullptr;  // [M][4][K/128]
  float unit[32];
  size_t cap = 0;
};

int digits8(int M, int K, const float* x, long ldx, Rows8& t) {
  const int G = K / 128, Mp = (M + 3) / 4 * 4;
  const size_t need = (size_t)Mp * 4 * K;
  if (t.cap < need) {
    free(t.d);
    free(t.sum);
    t.d = static_cast<int8_t*>(aligned_alloc(64, (need + 63) / 64 * 64));
    t.sum = static_cast<int32_t*>(aligned_alloc(64, ((size_t)Mp * 4 * G * 4 + 63) / 64 * 64));
    t.cap = t.d && t.sum ? need : 0;
    if (!t.cap) return 0;
  }
  memset(t.d + (size_t)M * 4 * K, 0, (size_t)(Mp - M) * 4 * K);
  for (int m = 0; m < M; ++m) {
    const float* r = x + m * ldx;
    __m512 big = _mm512_setzero_ps();
    for (int k = 0; k < K; k += 16) big = _mm512_max_ps(big, _mm512_abs_ps(_mm512_loadu_ps(r + k)));
    const float top = _mm512_reduce_max_ps(big);
    if (!(top <= 3.4e38f)) return 0;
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
          _mm_storeu_si128(reinterpret_cast<__m128i*>(t.d + ((size_t)m * 4 + l) * K + k),
                           _mm512_cvtepi32_epi8(d));
        }
      }
      for (int l = 0; l < 4; ++l) t.sum[((size_t)m * 4 + l) * G + g] = _mm512_reduce_add_epi32(s[l]);
    }
  }
  return 1;
}

}  // namespace

extern "C" int q4_amx8(int M, int N, int K, const float* x, long ldx, int rotate,
                       const uint8_t* qw, const float* sc, const float* bias, float* y) {
  if (M < 1 || M > 32 || N < 16 || N % 16 || K < 128 || K % 128 || ldx < K) return 0;
  static thread_local Rows8 t;
  static thread_local float* buf = nullptr;
  static thread_local size_t cap = 0;
  const float* rows = x;
  long ld = ldx;
  if (rotate) {
    const size_t need = (size_t)M * K;
    if (cap < need) {
      free(buf);
      buf = static_cast<float*>(aligned_alloc(64, (need * sizeof(float) + 63) / 64 * 64));
      cap = buf ? need : 0;
      if (!buf) return 0;
    }
    for (int m = 0; m < M; ++m)
      for (int b = 0; b < K; b += 128) {
        __m512 v[8];
        for (int j = 0; j < 8; ++j) v[j] = _mm512_loadu_ps(x + (size_t)m * ldx + b + 16 * j);
        skim::rotate128(v);
        for (int j = 0; j < 8; ++j) _mm512_storeu_ps(buf + (size_t)m * K + b + 16 * j, v[j]);
      }
    rows = buf;
    ld = K;
  }
  if (!digits8(M, K, rows, ld, t)) return 0;
  configure();
  const int G = K / 128, halves = (M + 3) / 4;
  const __m512i low = _mm512_set1_epi8(15);
  alignas(64) uint8_t bt[32][64];
  alignas(64) int32_t c[16][16];
  for (int nb = 0; nb < N / 16; ++nb) {
    __m512 acc[32];
    for (int m = 0; m < M; ++m) acc[m] = _mm512_setzero_ps();
    const uint8_t* w = qw + (size_t)nb * G * 1024;
    const float* s = sc + (size_t)nb * G * 16;
    for (int g = 0; g < G; ++g) {
      const uint8_t* wg = w + g * 1024;
      for (int j = 0; j < 16; ++j) {
        _mm_prefetch(reinterpret_cast<const char*>(wg + 4096 + 64 * j), _MM_HINT_T0);
        const __m512i v = _mm512_loadu_si512(wg + 64 * j);
        _mm512_store_si512(bt[2 * j], _mm512_and_si512(v, low));
        _mm512_store_si512(bt[2 * j + 1], _mm512_and_si512(_mm512_srli_epi16(v, 4), low));
      }
      _tile_loadd(6, bt[0], 64);
      _tile_loadd(7, bt[16], 64);
      const __m512 sv = _mm512_loadu_ps(s + g * 16);
      for (int h = 0; h < halves; ++h) {
        const int8_t* a = t.d + (size_t)h * 16 * K + g * 128;
        _tile_zero(0);
        _tile_loadd(4, a, K);
        _tile_loadd(5, a + 64, K);
        _tile_dpbsud(0, 4, 6);
        _tile_dpbsud(0, 5, 7);
        _tile_stored(0, c, 64);
        const int m1 = M - 4 * h < 4 ? M - 4 * h : 4;
        for (int i = 0; i < m1; ++i) {
          const int m = 4 * h + i;
          const int32_t* sm = t.sum + (size_t)m * 4 * G + g;
          __m512i T[4];
          for (int l = 0; l < 4; ++l)
            T[l] = _mm512_sub_epi32(_mm512_load_si512(c[4 * i + l]),
                                    _mm512_set1_epi32(8 * sm[(size_t)l * G]));
          const __m512i hi = _mm512_add_epi32(_mm512_slli_epi32(T[3], 8), T[2]);
          const __m512i lo = _mm512_add_epi32(_mm512_slli_epi32(T[1], 8), T[0]);
          const __m512 v = _mm512_fmadd_ps(_mm512_cvtepi32_ps(hi), _mm512_set1_ps(65536.0f),
                                           _mm512_cvtepi32_ps(lo));
          acc[m] = _mm512_fmadd_ps(v, _mm512_mul_ps(sv, _mm512_set1_ps(t.unit[m])), acc[m]);
        }
      }
    }
    for (int m = 0; m < M; ++m) {
      __m512 v = acc[m];
      if (bias) v = _mm512_add_ps(v, _mm512_loadu_ps(bias + nb * 16));
      _mm512_storeu_ps(y + (size_t)m * N + nb * 16, v);
    }
  }
  _tile_release();
  return 1;
}

// Limbs of the rows of a time convolution, read in place: row m = b * T + t takes
// `taps` segments of C values, segment j at x + (b * Tpad + t) * C + j * seg, so
// input k = j * C + c. x holds each batch item's frames with their zero padding
// (Tpad frames apart). Rows M to Mp are zero. `limbs` planes, as amx_prep.
extern "C" int amx_prep_taps(int M, int Mp, int C, int taps, long seg, int T, int Tpad,
                             int limbs, const float* x, uint16_t* out) {
  const int K = C * taps;
  if (Mp % 16 || Mp < M || C % 32 || taps < 1 || T < 1 || limbs < 1 || limbs > 3) return 0;
  const size_t plane = (size_t)Mp * K;
  for (int m = 0; m < Mp; ++m) {
    const size_t row = (size_t)(m / 16) * 16 * K + (size_t)(m % 16) * 32;
    const float* src = m < M ? x + ((size_t)(m / T) * Tpad + m % T) * C : nullptr;
    for (int j = 0; j < taps; ++j)
      for (int c = 0; c < C; c += 16) {
        const int k = j * C + c;
        const __m512 v = src ? _mm512_loadu_ps(src + j * seg + c) : _mm512_setzero_ps();
        limbs_out(v, limbs, plane, out + row + (size_t)(k / 32) * 512 + (k % 32));
      }
  }
  return 1;
}
