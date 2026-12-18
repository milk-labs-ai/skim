// Skim CPU encoder kernel: C[M,N] = sum over (i, j) of A_i[M,K] * B_j[K,N] with AMX.
// A_i are BF16 limbs of FP32 activations and B_j are BF16 parts of the release's
// 4-bit weights, which split exactly. Each product is exact in FP32 and tiles
// accumulate in FP32, so the result tracks an FP32 matrix product.
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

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

// Split FP32 values into three BF16 limbs with round-to-nearest-even.
inline __m256i bf16(__m512 v) { return (__m256i)_mm512_cvtneps_pbh(v); }
inline __m512 widen(__m256i h) {
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
}

}  // namespace

extern "C" int amx_init() {
  // Linux requires each process to request the tile data state.
  long r = syscall(SYS_arch_prctl, 0x1023, 18);
  return r == 0;
}

// x: M x K FP32 rows. out: limbs planes, each tile-blocked as [Mp/16][K/32][16][32]
// BF16 so that every 16 x 32 tile is contiguous. Rows past M are zero.
extern "C" void amx_split(int M, int Mp, int K, int limbs, const float* x,
                          uint16_t* out) {
  const size_t plane = (size_t)Mp * K;
  for (int m = 0; m < Mp; ++m) {
    const size_t row = (size_t)(m / 16) * 16 * K + (size_t)(m % 16) * 32;
    for (int k = 0; k < K; k += 32) {
      const size_t at = row + (size_t)(k / 32) * 512;
      for (int h = 0; h < 2; ++h) {
        __m512 r = m < M ? _mm512_loadu_ps(x + (size_t)m * K + k + 16 * h)
                         : _mm512_setzero_ps();
        for (int l = 0; l < limbs; ++l) {
          __m256i v = bf16(r);
          _mm256_storeu_si256((__m256i*)(out + l * plane + at + 16 * h), v);
          r = _mm512_sub_ps(r, widen(v));
        }
      }
    }
  }
}

// A: limbs planes of Mp x K BF16 (Mp multiple of 16).
// B: parts planes, each blocked as [N/16][K/2][16][2] BF16.
// pairs: npairs (limb, part) entries. C: Mp x N FP32, overwritten.
// K is processed in chunks sized so that the activation limbs stay in L2.
extern "C" int amx_gemm(int Mp, int N, int K, const uint16_t* A,
                        const uint16_t* B, int npairs, const uint8_t* pairs,
                        float* C, int kc, int mc) {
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
        if (k0 == 0) {
          _tile_zero(0);
          _tile_zero(1);
          _tile_zero(2);
          _tile_zero(3);
        } else {
          _tile_loadd(0, c, ldc);
          _tile_loadd(1, c + 16, ldc);
          _tile_loadd(2, c + 16 * (size_t)N, ldc);
          _tile_loadd(3, c + 16 * (size_t)N + 16, ldc);
        }
        for (int k = k0; k < k1; k += 32) {
          int la = -1, lb = -1;
          for (int p = 0; p < npairs; ++p) {
            int i = pairs[2 * p], j = pairs[2 * p + 1];
            if (i != la) {
              const uint16_t* a = A + i * aplane + (size_t)m * K + (size_t)k * 16;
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
        if (k0 == 0) {
          _tile_zero(0);
          _tile_zero(1);
        } else {
          _tile_loadd(0, c, ldc);
          _tile_loadd(1, c + 16, ldc);
        }
        for (int k = k0; k < k1; k += 32) {
          int la = -1, lb = -1;
          for (int p = 0; p < npairs; ++p) {
            int i = pairs[2 * p], j = pairs[2 * p + 1];
            if (i != la) {
              _tile_loadd(4, A + i * aplane + (size_t)m * K + (size_t)k * 16, 64);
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
