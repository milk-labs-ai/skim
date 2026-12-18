// Normalized Walsh-Hadamard transform of one 128-value block held in eight registers,
// in natural (Sylvester) order. Shared by the CPU kernels so both rotate identically.
#pragma once
#include <immintrin.h>

namespace skim {

// In-register butterfly for distances 1, 2, 4 and 8 within 16 lanes.
inline __m512 butterfly(__m512 a, int s) {
  const __m512i lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                                         12, 13, 14, 15);
  const __m512i partner = _mm512_xor_si512(lane, _mm512_set1_epi32(s));
  const __mmask16 upper = _mm512_test_epi32_mask(lane, _mm512_set1_epi32(s));
  __m512 b = _mm512_permutexvar_ps(partner, a);
  // Lower lane i: x_i + x_{i+s}. Upper lane i: x_{i-s} - x_i.
  return _mm512_mask_sub_ps(_mm512_add_ps(a, b), upper, b, a);
}

inline void rotate128(__m512 v[8]) {
  const __m512 norm = _mm512_set1_ps(0.08838834764831845f);
  for (int s = 1; s < 16; s <<= 1)
    for (int j = 0; j < 8; ++j) v[j] = butterfly(v[j], s);
  for (int s = 1; s < 8; s <<= 1)
    for (int j = 0; j < 8; ++j)
      if (!(j & s)) {
        __m512 lo = v[j], hi = v[j + s];
        v[j] = _mm512_add_ps(lo, hi);
        v[j + s] = _mm512_sub_ps(lo, hi);
      }
  for (int j = 0; j < 8; ++j) v[j] = _mm512_mul_ps(v[j], norm);
}

}  // namespace skim
