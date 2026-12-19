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

// Encoder attention heads from one product's rows: x holds B * T rows of ldx values,
// q at column 0, k at H * D and v at 2 * H * D. Each head of q and k gets an RMS
// norm over its D values (weights qw, kw), then the rotary embedding with cos and
// sin ([T][D]): y = x * cos + rotate_half(x) * sin. v is copied. Outputs are
// [B][H][T][D], the layout attention reads. The norm follows torch: the mean of
// squares is their sum divided by D, then x * (1 / sqrt(mean + eps)) * weight.
extern "C" int qkv_heads(int B, int T, int H, int D, const float* x, long ldx,
                         const float* qw, const float* kw, float eps, const float* cos,
                         const float* sin, float* q, float* k, float* v) {
  if (D % 32 || D > 256 || T < 1 || ldx < 3L * H * D) return 0;
  const int n = D / 16, half = n / 2;
  const __m512 zero = _mm512_setzero_ps();
  const __m512i sign = _mm512_set1_epi32(INT32_MIN);
  for (int b = 0; b < B; ++b)
    for (int t = 0; t < T; ++t) {
      const float* r = x + ((size_t)b * T + t) * ldx;
      const float* c = cos + (size_t)t * D;
      const float* s = sin + (size_t)t * D;
      for (int h = 0; h < H; ++h) {
        const size_t at = (((size_t)b * H + h) * T + t) * D;
        for (int which = 0; which < 2; ++which) {
          const float* src = r + (size_t)which * H * D + (size_t)h * D;
          const float* w = which ? kw : qw;
          float* dst = (which ? k : q) + at;
          __m512 e[16];
          __m512 sq = zero;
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
        const float* src = r + 2 * (size_t)H * D + (size_t)h * D;
        memcpy(v + at, src, sizeof(float) * (size_t)D);
      }
    }
  return 1;
}
