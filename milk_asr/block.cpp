// Skim CPU encoder block kernels over (batch, time, channel) FP32 rows.
#include <immintrin.h>
#include <stdint.h>
#include <string.h>

#include "vmath.h"

// The middle of the conformer convolution module, between its two pointwise
// products: GLU over the 2C-wide rows of x, zeroing frames where keep is 0, a
// depthwise convolution over time (k taps, length-preserving zero padding), batch
// norm in inference form (x * scale + shift) and SiLU. GLU is a * sigmoid(b) with
// sigmoid 1 / (1 + exp(-b)), as torch computes it. tmp: B x T x C scratch.
// w: k x C taps. bias may be null. out: B x T x C.
extern "C" int block_conv(int B, int T, int C, int k, const float* x,
                          const uint8_t* keep, const float* w, const float* bias,
                          const float* scale, const float* shift, float* tmp,
                          float* out) {
  if (C % 16 || k < 1 || k % 2 == 0 || T < 1) return 0;
  const int pad = (k - 1) / 2;
  const __m512 one = _mm512_set1_ps(1.0f);
  for (int b = 0; b < B; ++b) {
    for (int t = 0; t < T; ++t) {
      const float* r = x + ((size_t)b * T + t) * 2 * C;
      float* g = tmp + ((size_t)b * T + t) * C;
      if (!keep[(size_t)b * T + t]) {
        memset(g, 0, sizeof(float) * (size_t)C);
        continue;
      }
      for (int c = 0; c < C; c += 16) {
        const __m512 e = skim::exp_ps(
            _mm512_sub_ps(_mm512_setzero_ps(), _mm512_loadu_ps(r + C + c)));
        const __m512 s = _mm512_div_ps(one, _mm512_add_ps(one, e));
        _mm512_storeu_ps(g + c, _mm512_mul_ps(_mm512_loadu_ps(r + c), s));
      }
    }
    for (int t = 0; t < T; ++t) {
      float* o = out + ((size_t)b * T + t) * C;
      for (int c = 0; c < C; c += 16) {
        __m512 acc = bias ? _mm512_loadu_ps(bias + c) : _mm512_setzero_ps();
        for (int j = 0; j < k; ++j) {
          const int ti = t + j - pad;
          if (ti < 0 || ti >= T) continue;
          acc = _mm512_fmadd_ps(
              _mm512_loadu_ps(tmp + ((size_t)b * T + ti) * C + c),
              _mm512_loadu_ps(w + (size_t)j * C + c), acc);
        }
        acc = _mm512_add_ps(_mm512_mul_ps(acc, _mm512_loadu_ps(scale + c)),
                            _mm512_loadu_ps(shift + c));
        _mm512_storeu_ps(o + c, skim::silu_ps(acc));
      }
    }
  }
  return 1;
}
