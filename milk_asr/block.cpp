// Skim CPU encoder block kernels over (batch, time, channel) FP32 rows.
#include <immintrin.h>
#include <math.h>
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

// The alignment head's masked GroupNorm with one group, on channels-last frames:
// for each batch item, mean and biased variance over the channels of the frames
// where mask is nonzero, then ((x - mean) / sqrt(var + eps)) * w + b, times the mask,
// as the stock module computes them in FP32. The statistics are summed in double.
// x: (B, T, C). out: (B, T + 2 * pad, C) with `pad` zero frames on each side.
extern "C" int head_norm(int B, int T, int C, const float* x, const float* mask,
                         const float* w, const float* bias, float eps, int pad,
                         float* out) {
  if (B < 1 || T < 1 || C % 16 || pad < 0) return 0;
  const int Tp = T + 2 * pad;
  for (int b = 0; b < B; ++b) {
    const float* xb = x + (size_t)b * T * C;
    const float* mb = mask + (size_t)b * T;
    float* ob = out + (size_t)b * Tp * C;
    double sum = 0;
    long count = 0;
    for (int t = 0; t < T; ++t) {
      if (mb[t] == 0.0f) continue;
      for (int c = 0; c < C; ++c) sum += xb[(size_t)t * C + c];
      count += C;
    }
    const double mean = count ? sum / count : 0.0;
    double ss = 0;
    for (int t = 0; t < T; ++t) {
      if (mb[t] == 0.0f) continue;
      for (int c = 0; c < C; ++c) {
        const double d = xb[(size_t)t * C + c] - mean;
        ss += d * d;
      }
    }
    const __m512 mu = _mm512_set1_ps((float)mean);
    const __m512 sd = _mm512_set1_ps(sqrtf((float)(count ? ss / count : 0.0) + eps));
    memset(ob, 0, (size_t)pad * C * sizeof(float));
    memset(ob + (size_t)(pad + T) * C, 0, (size_t)pad * C * sizeof(float));
    for (int t = 0; t < T; ++t) {
      float* o = ob + (size_t)(pad + t) * C;
      const __m512 keep = _mm512_set1_ps(mb[t]);
      for (int c = 0; c < C; c += 16) {
        __m512 v = _mm512_div_ps(_mm512_sub_ps(_mm512_loadu_ps(xb + (size_t)t * C + c), mu), sd);
        v = _mm512_add_ps(_mm512_mul_ps(v, _mm512_loadu_ps(w + c)), _mm512_loadu_ps(bias + c));
        _mm512_storeu_ps(o + c, _mm512_mul_ps(v, keep));
      }
    }
  }
  return 1;
}
