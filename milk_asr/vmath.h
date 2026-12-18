// Vector math shared by the CPU kernels.
#pragma once
#include <immintrin.h>

namespace skim {

// exp(x) by Cody-Waite reduction and a degree-6 polynomial, under one ulp.
inline __m512 exp_ps(__m512 x) {
  const __m512 q = _mm512_roundscale_ps(
      _mm512_mul_ps(x, _mm512_set1_ps(1.442695040888963407359924681001892137f)),
      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 s = _mm512_fmadd_ps(q, _mm512_set1_ps(-0.693145751953125f), x);
  s = _mm512_fmadd_ps(q, _mm512_set1_ps(-1.428606765330187045e-06f), s);
  __m512 u = _mm512_set1_ps(0.000198527617612853646278381f);
  u = _mm512_fmadd_ps(u, s, _mm512_set1_ps(0.00139304355252534151077271f));
  u = _mm512_fmadd_ps(u, s, _mm512_set1_ps(0.00833336077630519866943359f));
  u = _mm512_fmadd_ps(u, s, _mm512_set1_ps(0.0416664853692054748535156f));
  u = _mm512_fmadd_ps(u, s, _mm512_set1_ps(0.166666671633720397949219f));
  u = _mm512_fmadd_ps(u, s, _mm512_set1_ps(0.5f));
  u = _mm512_add_ps(_mm512_set1_ps(1.0f),
                    _mm512_fmadd_ps(_mm512_mul_ps(s, s), u, s));
  // 2^q * u, saturating to 0 and infinity like exp.
  return _mm512_scalef_ps(u, q);
}

// x / (1 + exp(-x)), as torch computes SiLU.
inline __m512 silu_ps(__m512 x) {
  const __m512 e = exp_ps(_mm512_sub_ps(_mm512_setzero_ps(), x));
  return _mm512_div_ps(x, _mm512_add_ps(_mm512_set1_ps(1.0f), e));
}

}  // namespace skim
