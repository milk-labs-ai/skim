// Skim CPU products on AMX 8-bit tiles: Y[M,N] = bias + X[M,K] * W[N,K]^T for 4-bit
// release weights W = q * S, q integers in [-8, 7] with one FP32 scale per 128 inputs.
// amx8_gemm and amx8_swiglu take the encoder's many rows, amx8_rows a decoding step's few.
//
// Each row's 128-value group is a fixed-point integer vector X = round(x / unit) with
// its own FP32 unit, set so that the group's largest magnitude nearly fills D balanced
// signed 8-bit digits: x = unit * sum_l 256^l d_l. Three digits hold 23 bits and a
// sign, two hold 15. Every digit times the 8-bit weights sums exactly in 32-bit
// integers over the group. The D sums are then combined and scaled in FP32 and added
// over groups. With three digits the result is closer to the exact product than an
// FP32 matrix product is.
//
// One tile product covers 64 inputs of 16 rows and 16 columns for one digit, so a group
// takes 2 * D of them, against 12 for three BF16 limbs.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "fwht.h"
#include "vmath.h"

namespace {

// Bytes that grow as needed, one per thread.
struct Buffer {
  void* p = nullptr;
  size_t n = 0;
  void* get(size_t bytes) {
    if (n < bytes) {
      free(p);
      p = aligned_alloc(64, (bytes + 63) / 64 * 64);
      n = p ? bytes : 0;
    }
    return p;
  }
};

// Sums of 16 rows of one chunk's columns. Rows are one cache line longer than the chunk,
// so that they do not share L1 sets.
float* block_rows(size_t lda) {
  static thread_local Buffer rows;
  return static_cast<float*>(rows.get(16 * lda * sizeof(float)));
}

struct alignas(64) Config {
  uint8_t palette;
  uint8_t start;
  uint8_t pad[14];
  uint16_t colsb[16];
  uint8_t rows[16];
};

// All tiles 16 rows of 64 bytes, but for tiles 0 to 1 of r0 rows and 2 to 3 of r2.
void configure(int r0 = 16, int r2 = 16) {
  Config c;
  memset(&c, 0, sizeof c);
  c.palette = 1;
  for (int t = 0; t < 8; ++t) {
    c.rows[t] = t < 2 ? r0 : t < 4 ? r2 : 16;
    c.colsb[t] = 64;
  }
  _tile_loadconfig(&c);
}

// Activations of Mp rows (a multiple of 16) and K inputs, `D` digits:
//   int8 [Mp/16][K/128][2 k steps][D digits][16 rows][64], then
//   FP32 [Mp/16][K/128][16 rows], the units.
// Byte 4i + c of a 64-byte tile row holds input 16c + i of its k step.
struct Input {
  int8_t* d;
  float* unit;
  int G, D;
  Input(void* at, int Mp, int K, int digits)
      : d(static_cast<int8_t*>(at)),
        unit(reinterpret_cast<float*>(d + (size_t)Mp * K * digits)),
        G(K / 128),
        D(digits) {}
  int8_t* digit(int m, int g) const {
    return d + ((size_t)(m / 16) * G + g) * D * 2048 + (m % 16) * 64;
  }
  float* units(int m, int g) const {
    return unit + ((size_t)(m / 16) * G + g) * 16 + m % 16;
  }
};

// Digits and unit of one row's group: 64 bytes for each digit, `plane` bytes apart, in
// each of two k steps, `step` bytes apart.
template <int D>
inline void digits(const __m512 v[8], int8_t* at, float* unit, size_t plane = 1024,
                   size_t step = D * 1024) {
  // Magnitudes compare as integers, which also ranks a NaN above every number, so a
  // group that is not finite gets a unit that is not.
  __m512i big = _mm512_castps_si512(_mm512_abs_ps(v[0]));
  for (int j = 1; j < 8; ++j)
    big = _mm512_max_epi32(big, _mm512_castps_si512(_mm512_abs_ps(v[j])));
  const float top = _mm_cvtss_f32(_mm_castsi128_ps(_mm_cvtsi32_si128(_mm512_reduce_max_epi32(big))));
  // Balanced digits reach 0x7f7f7f (three) and 0x7f7f (two). Stay a rounding below.
  const float full = D == 3 ? 8355000.0f : 32639.0f;
  // A subnormal group rounds to zero, as its products vanish in FP32 sums.
  const float scale = top > 1e-30f ? full / top : 0.0f;
  *unit = top / full;
  const __m512 f = _mm512_set1_ps(scale);
  // (X + 0x808080) ^ 0x808080 has the balanced digits of X as its low bytes.
  const __m512i half = _mm512_set1_epi32(0x808080);
  const __mmask64 odd = 0xaaaaaaaaaaaaaaaaull;
  const __mmask32 up = 0xaaaaaaaau;
  for (int s = 0; s < 2; ++s) {
    __m512i y[4];
    for (int j = 0; j < 4; ++j) {
      const __m512i X = _mm512_cvt_roundps_epi32(_mm512_mul_ps(v[4 * s + j], f),
                                                 _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      y[j] = _mm512_xor_si512(_mm512_add_epi32(X, half), half);
    }
    // Transpose the 4 x 4 bytes of each lane: digit l of the four registers.
    const __m512i a = _mm512_mask_blend_epi8(odd, y[0], _mm512_slli_epi32(y[1], 8));
    const __m512i b = _mm512_mask_blend_epi8(odd, _mm512_srli_epi32(y[0], 8), y[1]);
    const __m512i c = _mm512_mask_blend_epi8(odd, y[2], _mm512_slli_epi32(y[3], 8));
    const __m512i d = _mm512_mask_blend_epi8(odd, _mm512_srli_epi32(y[2], 8), y[3]);
    int8_t* o = at + s * step;
    _mm512_storeu_si512(o, _mm512_mask_blend_epi16(up, a, _mm512_slli_epi32(c, 16)));
    _mm512_storeu_si512(o + plane, _mm512_mask_blend_epi16(up, b, _mm512_slli_epi32(d, 16)));
    if (D == 3)
      _mm512_storeu_si512(o + 2 * plane, _mm512_mask_blend_epi16(up, _mm512_srli_epi32(a, 16), c));
  }
}

template <int D>
inline void no_digits(int8_t* at, float* unit) {
  for (int p = 0; p < 2 * D; ++p) _mm512_storeu_si512(at + p * 1024, _mm512_setzero_si512());
  *unit = 0;
}

template <int D>
void prep(int M, int Mp, int K, long ldx, int rotate, const float* x, const float* w, float eps,
          const Input& out) {
  for (int m = 0; m < Mp; ++m) {
    if (m >= M) {
      for (int g = 0; g < K / 128; ++g) no_digits<D>(out.digit(m, g), out.units(m, g));
      continue;
    }
    const float* xr = x + m * ldx;
    __m512 r = _mm512_set1_ps(1.0f);
    if (w) {
      __m512 a[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(),
                     _mm512_setzero_ps()};
      for (int k = 0; k < K; k += 64)
        for (int j = 0; j < 4; ++j) {
          const __m512 v = _mm512_loadu_ps(xr + k + 16 * j);
          a[j] = _mm512_add_ps(a[j], _mm512_mul_ps(v, v));
        }
      const float sum = _mm512_reduce_add_ps(
          _mm512_add_ps(_mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3])));
      // torch's vectorized rsqrt: 1 / sqrt, each correctly rounded.
      const __m512 d = _mm512_sqrt_ps(_mm512_set1_ps(sum / (float)K + eps));
      r = _mm512_div_ps(_mm512_set1_ps(1.0f), d);
    }
    for (int g = 0; g < K / 128; ++g) {
      __m512 v[8];
      for (int j = 0; j < 8; ++j) {
        const int k = 128 * g + 16 * j;
        v[j] = _mm512_loadu_ps(xr + k);
        if (w) v[j] = _mm512_mul_ps(_mm512_loadu_ps(w + k), _mm512_mul_ps(v[j], r));
      }
      if (rotate) skim::rotate128(v);
      digits<D>(v, out.digit(m, g), out.units(m, g));
    }
  }
}

// Where a product's rows go: out[m] = y[m], or onto[m] + gain * y[m], for the M valid
// rows. Both hold N columns, ld apart.
struct Output {
  int M;
  float* out;
  const float* onto;
  float gain;
  size_t ldo, ldr;
};

// The digit sums of one group of a 16-row, 32-column block, still to be scaled and added
// to c: t[2 * l + h] holds digit l of column half h. The last group's results go to `to`
// if it is set, from row m and column n on.
struct Sums {
  const int32_t (*t)[16][16];
  const float *unit, *s, *bias;
  float* c;
  bool first;
  const Output* to;
  int m, n;
};

// Rows I % 16 to J of column half I / 16: c = unit * s * sum + c, or + bias for the
// first group. The digit sums combine exactly in 32 bits, as each is below 2^17.
template <int D, int I, int J>
inline __attribute__((always_inline)) void finish(const Sums& p, size_t ldc) {
  const int h = I / 16;
  const __m512 s = _mm512_loadu_ps(p.s + 16 * h);
  const __m512 bias = p.first && p.bias ? _mm512_loadu_ps(p.bias + 16 * h) : _mm512_setzero_ps();
#pragma GCC unroll 8
  for (int r = I % 16; r < I % 16 + J - I; ++r) {
    const __m512i lo = _mm512_add_epi32(_mm512_slli_epi32(_mm512_load_si512(p.t[2 + h][r]), 8),
                                        _mm512_load_si512(p.t[h][r]));
    __m512 v = _mm512_cvtepi32_ps(lo);
    if (D == 3)
      v = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(p.t[2 * D - 2 + h][r])),
                          _mm512_set1_ps(65536.0f), v);
    float* at = p.c + r * ldc + 16 * h;
    const __m512 prior = p.first ? bias : _mm512_loadu_ps(at);
    __m512 y = _mm512_fmadd_ps(v, _mm512_mul_ps(s, _mm512_set1_ps(p.unit[r])), prior);
    if (!p.to) {
      _mm512_storeu_ps(at, y);
    } else if (p.m + r < p.to->M) {
      const size_t col = p.n + 16 * h;
      if (p.to->onto)
        y = _mm512_fmadd_ps(y, _mm512_set1_ps(p.to->gain),
                            _mm512_loadu_ps(p.to->onto + (p.m + r) * p.to->ldr + col));
      _mm512_storeu_ps(p.to->out + (p.m + r) * p.to->ldo + col, y);
    }
  }
}

// Digit sums of one group of a 16-row, 32-column block into t, while finishing the
// group before it. A tile product takes 16 cycles and its result 52, so the core would
// wait on these sums to scale them. Scaling the previous ones between the products
// fills that time.
// a: the group's activation tiles. b: its weights for these columns, [2 k steps]
// [2 halves of 16 columns][16][64]. Also issues `ahead` L2 prefetches from *pf, up to
// end, per k step.
template <int D>
inline void group(const int8_t* a, const int8_t* b, int32_t (*t)[16][16], const Sums* before,
                  size_t ldc, const char*& pf, const char* end, int ahead) {
  _tile_zero(0);
  _tile_zero(1);
  _tile_zero(2);
  _tile_zero(3);
  if (D == 3) {
    _tile_zero(4);
    _tile_zero(5);
  }
  // Six sums leave one tile for each operand. This order loads seven for six products.
  for (int i = 0; i < ahead && pf < end; ++i, pf += 64) _mm_prefetch(pf, _MM_HINT_T1);
  _tile_loadd(6, a, 64);
  _tile_loadd(7, b, 64);
  _tile_dpbssd(0, 6, 7);
  _tile_loadd(7, b + 1024, 64);
  _tile_dpbssd(1, 6, 7);
  _tile_loadd(6, a + 1024, 64);
  _tile_dpbssd(3, 6, 7);
  if (before) finish<D, 0, 8>(*before, ldc);
  _tile_loadd(7, b, 64);
  _tile_dpbssd(2, 6, 7);
  if (D == 3) {
    _tile_loadd(6, a + 2048, 64);
    _tile_dpbssd(4, 6, 7);
    _tile_loadd(7, b + 1024, 64);
    _tile_dpbssd(5, 6, 7);
  }
  if (before) finish<D, 8, 16>(*before, ldc);
  a += D * 1024;
  b += 2048;
  for (int i = 0; i < ahead && pf < end; ++i, pf += 64) _mm_prefetch(pf, _MM_HINT_T1);
  _tile_loadd(6, a, 64);
  _tile_loadd(7, b, 64);
  _tile_dpbssd(0, 6, 7);
  _tile_loadd(7, b + 1024, 64);
  _tile_dpbssd(1, 6, 7);
  _tile_loadd(6, a + 1024, 64);
  _tile_dpbssd(3, 6, 7);
  if (before) finish<D, 16, 24>(*before, ldc);
  _tile_stored(0, t[0], 64);
  _tile_loadd(7, b, 64);
  _tile_dpbssd(2, 6, 7);
  _tile_stored(1, t[1], 64);
  if (D == 3) {
    _tile_loadd(6, a + 2048, 64);
    _tile_dpbssd(4, 6, 7);
    _tile_stored(3, t[3], 64);
    _tile_loadd(7, b + 1024, 64);
    _tile_dpbssd(5, 6, 7);
  }
  if (before) finish<D, 24, 32>(*before, ldc);
  _tile_stored(2, t[2], 64);
  if (D == 3) {
    _tile_stored(4, t[2 * D - 2], 64);
    _tile_stored(5, t[2 * D - 1], 64);
  } else {
    _tile_stored(3, t[3], 64);
  }
}

// Columns n0 to n1 of N, one chunk of the weights, and the prefetches of the next into
// L2, spread over this chunk's k steps so that its first pass does not wait on memory.
struct Chunk {
  const int8_t* at;
  const char *pf, *end;
  int n0, n1, ahead;
  Chunk(const int8_t* B, int Mp, int N, int K, int nc, int first)
      : at(B + (size_t)first * K), n0(first), n1(first + nc < N ? first + nc : N) {
    const int n2 = n1 + nc < N ? n1 + nc : N;
    pf = reinterpret_cast<const char*>(B + (size_t)n1 * K);
    end = pf + (size_t)(n2 - n1) * K;
    const long steps = (long)(Mp / 16) * (K / 64) * ((n1 - n0) / 32);
    ahead = (int)(((long)(n2 - n1) * K / 64 + steps - 1) / steps);
  }
  // All groups of rows m to m + 16, summed in c, 16 rows of these columns. The result
  // stays there, or goes to `to`.
  template <int D>
  void rows(const Input& in, int m, int N, const float* S, const float* bias, float* c,
            size_t ldc, const Output* to = nullptr) {
    alignas(64) int32_t t[2][2 * D][16][16];
    Sums last;
    const Sums* before = nullptr;
    int i = 0;
    for (int g = 0; g < in.G; ++g)
      for (int n = n0; n < n1; n += 32, i ^= 1) {
        group<D>(in.digit(m, g), at + (size_t)g * (n1 - n0) * 128 + (size_t)(n - n0) * 128, t[i],
                 before, ldc, pf, end, ahead);
        last = {t[i], in.units(m, g), S + (size_t)g * N + n, bias ? bias + n : nullptr,
                c + (n - n0), g == 0, g == in.G - 1 ? to : nullptr, m, n};
        before = &last;
      }
    finish<D, 0, 8>(last, ldc);
    finish<D, 8, 16>(last, ldc);
    finish<D, 16, 24>(last, ldc);
    finish<D, 24, 32>(last, ldc);
  }
};

template <int D>
void gemm(int Mp, int N, int K, const Input& in, const int8_t* B, const float* S,
          const float* bias, const Output& to, int nc, float* acc, size_t lda) {
  configure();
  for (int n0 = 0; n0 < N; n0 += nc) {
    Chunk chunk(B, Mp, N, K, nc, n0);
    for (int m = 0; m < Mp; m += 16) chunk.rows<D>(in, m, N, S, bias, acc, lda, &to);
  }
  _tile_release();
}

template <int D>
void swiglu(int M, int Mp, int N, int K, const Input& in, const int8_t* B, const float* S,
            const float* bias, int rotate, const Input& out, int nc, float* acc, size_t lda) {
  configure();
  for (int n0 = 0; n0 < N; n0 += nc) {
    Chunk chunk(B, Mp, N, K, nc, n0);
    for (int m = 0; m < Mp; m += 16) {
      chunk.rows<D>(in, m, N, S, bias, acc, lda);
      for (int r = 0; r < 16; ++r)
        for (int p = 0; p < chunk.n1 - n0; p += 256) {
          // 128 SwiGLU columns come from 8 interleaved column pairs.
          const int g = (n0 + p) / 256;
          if (m + r >= M) {
            no_digits<D>(out.digit(m + r, g), out.units(m + r, g));
            continue;
          }
          const float* a = acc + r * lda + p;
          __m512 v[8];
          for (int j = 0; j < 8; ++j)
            v[j] = _mm512_mul_ps(skim::silu_ps(_mm512_load_ps(a + 32 * j)),
                                 _mm512_load_ps(a + 32 * j + 16));
          if (rotate) skim::rotate128(v);
          digits<D>(v, out.digit(m + r, g), out.units(m + r, g));
        }
    }
  }
  _tile_release();
}

}  // namespace

// x: M rows of K FP32 values, ldx apart. With w, each row first gets an RMS norm,
// w * (x * rsqrt(mean(x * x) + eps)), as torch computes it but for the order of the
// mean's sum. `rotate` then applies the Hadamard rotation to each group. out takes Mp
// rows in the layout of Input; rows past M are zero.
extern "C" int amx8_prep(int M, int Mp, int K, long ldx, int rotate, int digits, const float* x,
                         const float* w, float eps, void* out) {
  if (Mp % 16 || Mp < M || K % 128) return 0;
  const Input in(out, Mp, K, digits);
  if (digits == 3) return prep<3>(M, Mp, K, ldx, rotate, x, w, eps, in), 1;
  if (digits == 2) return prep<2>(M, Mp, K, ldx, rotate, x, w, eps, in), 1;
  return 0;
}

// C[M,N] = Y, or onto + gain * Y with `onto`, for Y = bias + A * W^T. The rows of C are
// ldc apart and those of onto ldr. They may be the same memory. A: from amx8_prep, with Mp
// rows. B: the integers q in chunks of nc columns (the last may be narrower), each [K/128]
// [blocks of 32 columns][2 k steps][2 halves][16][16 columns][4], the order the kernel
// reads them in, with the input order of A. S: FP32 [K/128][N]. bias: N values or null.
// The sums of 16 rows stay in L1 while a chunk's weights pass over them from L2. Only the
// last group writes to C.
extern "C" int amx8_gemm(int M, int Mp, int N, int K, void* A, const int8_t* B, const float* S,
                         const float* bias, const float* onto, long ldr, float gain, float* C,
                         long ldc, int nc, int digits) {
  if (Mp % 16 || Mp < M || N % 32 || K % 128 || nc % 32 || nc < 32) return 0;
  const size_t lda = nc + 16;
  float* acc = block_rows(lda);
  if (!acc) return 0;
  const Input in(A, Mp, K, digits);
  const Output to{M, C, onto, gain, (size_t)ldc, (size_t)ldr};
  if (digits == 3) return gemm<3>(Mp, N, K, in, B, S, bias, to, nc, acc, lda), 1;
  if (digits == 2) return gemm<2>(Mp, N, K, in, B, S, bias, to, nc, acc, lda), 1;
  return 0;
}

// The SwiGLU feed-forward's first product, written straight into the digits of the
// second: out = digits of SiLU(gate) * up for the M valid rows, rotated in 128-wide
// blocks if `rotate`, and zero for rows M to Mp, as amx8_prep makes them. B, S and bias
// hold the gate and up columns interleaved in 16-column blocks (gate block i at columns
// 32i, up block i at 32i + 16), so out has N / 2 inputs.
extern "C" int amx8_swiglu(int M, int Mp, int N, int K, void* A, const int8_t* B, const float* S,
                           const float* bias, int rotate, void* out, int nc, int digits) {
  if (Mp % 16 || Mp < M || N % 256 || K % 128 || nc % 256 || nc < 256) return 0;
  const size_t lda = nc + 16;
  float* rows8 = block_rows(lda);
  if (!rows8) return 0;
  const Input in(A, Mp, K, digits), mid(out, Mp, N / 2, digits);
  if (digits == 3) return swiglu<3>(M, Mp, N, K, in, B, S, bias, rotate, mid, nc, rows8, lda), 1;
  if (digits == 2) return swiglu<2>(M, Mp, N, K, in, B, S, bias, rotate, mid, nc, rows8, lda), 1;
  return 0;
}

namespace {

constexpr int kRows = 5;    // Rows of three digits that fit one tile.
constexpr int kTiles = 2;   // Tiles of rows.
constexpr int kRing = 8;    // Unpacked weight blocks, 2 KB each. More would crowd L1.
constexpr int kLead = 6;    // Blocks unpacked ahead of the tiles.
constexpr int kAhead = 2048;  // Bytes prefetched ahead of the unpacking.

}  // namespace

// y[M,N] = bias + x * W^T for M <= 10 rows of x (ldx apart), as in a decoding step, from
// the release's 4-bit weights. `rotate` applies the Hadamard rotation to each group
// first. A tile row holds one digit of one row of x, so five rows of three digits take
// one tile and a group of 16 outputs two products.
//
// W: blocks of 1 KB, [N/16][K/128][16][64]. Byte 4i + c of vector j holds input 16c + j
// of output i, plus 8, in its low nibble and input 64 + 16c + j in its high nibble.
// S: FP32 [N/16][K/128][16].
//
// The products are a small part of the work. Reading each block, unpacking it to bytes
// and loading those into tiles takes most of it, and a tile load that follows its bytes'
// stores too closely waits for them. So blocks are unpacked a few ahead of the tiles, and
// a block's sums are scaled after the next block's products are issued.
extern "C" int amx8_rows(int M, int N, int K, const float* x, long ldx, int rotate,
                         const uint8_t* W, const float* S, const float* bias, float* y) {
  constexpr int D = 3;
  if (M < 1 || M > kRows * kTiles || N < 16 || N % 16 || K < 128 || K % 128 || ldx < K)
    return 0;
  static thread_local Buffer digit_buffer, unit_buffer, weight_buffer;
  const int G = K / 128, H = (M + kRows - 1) / kRows, last = M - (H - 1) * kRows;
  // Digits [G][H][2 k steps][16 tile rows][64], units [G][M].
  int8_t* A = static_cast<int8_t*>(digit_buffer.get((size_t)G * H * 2048));
  float* unit = static_cast<float*>(unit_buffer.get((size_t)G * M * sizeof(float)));
  int8_t* ring = static_cast<int8_t*>(weight_buffer.get(kRing * 2048));
  if (!A || !unit || !ring) return 0;
  for (int m = 0; m < M; ++m)
    for (int g = 0; g < G; ++g) {
      __m512 v[8];
      for (int j = 0; j < 8; ++j) v[j] = _mm512_loadu_ps(x + m * ldx + g * 128 + 16 * j);
      if (rotate) skim::rotate128(v);
      digits<D>(v, A + ((size_t)g * H + m / kRows) * 2048 + (m % kRows) * D * 64,
                unit + (size_t)g * M + m, 64, 1024);
    }
  configure(kRows * D, last * D);

  // A nibble q + 8 to the byte q: bits 0 to 2 stay and bit 3, inverted, fills the rest.
  const __m512i low = _mm512_set1_epi64(0x0102040808080808ull);
  const __m512i high = _mm512_set1_epi64(0x1020408080808080ull);
  const size_t blocks = (size_t)(N / 16) * G;
  auto unpack = [&](size_t i) __attribute__((always_inline)) {
    if (i >= blocks) return;
    const uint8_t* w = W + i * 1024;
    int8_t* b = ring + (i % kRing) * 2048;
    for (int j = 0; j < 16; ++j) {
      _mm_prefetch(reinterpret_cast<const char*>(w + kAhead + 64 * j), _MM_HINT_T0);
      const __m512i v = _mm512_loadu_si512(w + 64 * j);
      _mm512_store_si512(b + 64 * j, _mm512_gf2p8affine_epi64_epi8(v, low, 0xf8));
      _mm512_store_si512(b + 1024 + 64 * j, _mm512_gf2p8affine_epi64_epi8(v, high, 0xf8));
    }
  };
  for (int i = 0; i < kLead; ++i) unpack(i);

  alignas(64) int32_t t[2][kTiles][16][16];
  for (int n = 0; n < N / 16; ++n) {
    __m512 acc[kRows * kTiles];
    for (int m = 0; m < M; ++m)
      acc[m] = bias ? _mm512_loadu_ps(bias + n * 16) : _mm512_setzero_ps();
    auto finish = [&](int g) __attribute__((always_inline)) {
      const __m512 s = _mm512_loadu_ps(S + ((size_t)n * G + g) * 16);
      for (int m = 0; m < M; ++m) {
        const int32_t(*d)[16] = t[g % 2][m / kRows] + (m % kRows) * D;
        const __m512i lo = _mm512_add_epi32(_mm512_slli_epi32(_mm512_load_si512(d[1]), 8),
                                            _mm512_load_si512(d[0]));
        const __m512 v = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(d[2])),
                                         _mm512_set1_ps(65536.0f), _mm512_cvtepi32_ps(lo));
        const __m512 u = _mm512_set1_ps(unit[(size_t)g * M + m]);
        acc[m] = _mm512_fmadd_ps(v, _mm512_mul_ps(s, u), acc[m]);
      }
    };
    for (int g = 0; g < G; ++g) {
      const size_t i = (size_t)n * G + g;
      const int8_t *a = A + (size_t)g * H * 2048, *b = ring + (i % kRing) * 2048;
      unpack(i + kLead);
      _tile_loadd(6, b, 64);
      _tile_loadd(7, b + 1024, 64);
      if (H == 2) {
        _tile_zero(0);
        _tile_loadd(1, a, 64);
        _tile_dpbssd(0, 1, 6);
        _tile_loadd(1, a + 1024, 64);
        _tile_dpbssd(0, 1, 7);
        _tile_stored(0, t[g % 2][0], 64);
        a += 2048;
      }
      _tile_zero(2);
      _tile_loadd(3, a, 64);
      _tile_dpbssd(2, 3, 6);
      _tile_loadd(3, a + 1024, 64);
      _tile_dpbssd(2, 3, 7);
      _tile_stored(2, t[g % 2][H - 1], 64);
      if (g) finish(g - 1);
    }
    finish(G - 1);
    for (int m = 0; m < M; ++m) _mm512_storeu_ps(y + (size_t)m * N + n * 16, acc[m]);
  }
  _tile_release();
  return 1;
}
