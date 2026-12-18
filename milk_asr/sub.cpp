// Skim CPU subsampling kernels, channels-last (batch, time, freq, channel) FP32.
// The stock module runs a single-channel 3x3 convolution, SiLU and 256-group 3x3
// depthwise convolutions in NCHW, each over a full-resolution tensor. These kernels
// compute the same layers and time masks. The first convolution's rows are made
// on demand in a three-row ring and consumed by the depthwise layer, so the largest
// tensor is never stored. Sums are FP32 in a fixed order and SiLU uses an exp within
// one ulp, so results differ from the stock module only by FP32 rounding.
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

namespace {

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

// One 3x3, stride 2, padding 1 depthwise output row over channels-last input rows.
// rows[i] is input row 2t + i - 1 (F x C) or null outside the input.
void depthwise_row(int F, int C, const float* const rows[3], const float* w,
                   const float* b, float* out) {
  const int Fo = (F - 1) / 2 + 1;
  for (int c = 0; c < C; c += 16) {
    __m512 k[9];
    for (int j = 0; j < 9; ++j) k[j] = _mm512_loadu_ps(w + j * C + c);
    const __m512 bias = _mm512_loadu_ps(b + c);
    for (int f = 0; f < Fo; ++f) {
      __m512 acc = bias;
      for (int i = 0; i < 3; ++i) {
        if (!rows[i]) continue;
        for (int j = 0; j < 3; ++j) {
          const int fi = 2 * f + j - 1;
          if (fi < 0 || fi >= F) continue;
          acc = _mm512_fmadd_ps(_mm512_loadu_ps(rows[i] + (size_t)fi * C + c),
                                k[3 * i + j], acc);
        }
      }
      _mm512_storeu_ps(out + (size_t)f * C + c, acc);
    }
  }
}

// One row of the single-channel first layer, masked, then SiLU.
// x: T x F features of one item. Writes F1 x C.
void first_row(int T, int F, int C, const float* x, int t, bool live,
               const float* w, const float* b, float* out) {
  const int F1 = (F - 1) / 2 + 1;
  if (!live) {
    // Masked rows: SiLU(0 * h) is zero.
    memset(out, 0, sizeof(float) * (size_t)F1 * C);
    return;
  }
  for (int c = 0; c < C; c += 16) {
    __m512 k[9];
    for (int j = 0; j < 9; ++j) k[j] = _mm512_loadu_ps(w + j * C + c);
    const __m512 bias = _mm512_loadu_ps(b + c);
    for (int f = 0; f < F1; ++f) {
      __m512 acc = bias;
      for (int i = 0; i < 3; ++i) {
        const int ti = 2 * t + i - 1;
        if (ti < 0 || ti >= T) continue;
        for (int j = 0; j < 3; ++j) {
          const int fi = 2 * f + j - 1;
          if (fi < 0 || fi >= F) continue;
          acc = _mm512_fmadd_ps(_mm512_set1_ps(x[(size_t)ti * F + fi]),
                                k[3 * i + j], acc);
        }
      }
      _mm512_storeu_ps(out + (size_t)f * C + c, silu_ps(acc));
    }
  }
}

}  // namespace

// First layer (1 -> C channels), its time mask and SiLU, then a depthwise layer
// and its mask. x: B x T x F masked features. len1, len2: valid output rows per
// item after each layer. w1, wd: 9 x C taps, row-major over the 3x3 window.
// out: B x T2 x F2 x C.
extern "C" int sub_front(int B, int T, int F, int C, const float* x,
                         const int* len1, const int* len2, const float* w1,
                         const float* b1, const float* wd, const float* bd,
                         float* out) {
  if (C % 16 || T < 1 || F < 1) return 0;
  const int T1 = (T - 1) / 2 + 1, F1 = (F - 1) / 2 + 1;
  const int T2 = (T1 - 1) / 2 + 1, F2 = (F1 - 1) / 2 + 1;
  const size_t row = (size_t)F1 * C;
  float* ring = (float*)aligned_alloc(64, sizeof(float) * 3 * row);
  if (!ring) return 0;
  for (int b = 0; b < B; ++b) {
    const float* xb = x + (size_t)b * T * F;
    int held[3] = {-1, -1, -1};
    for (int t2 = 0; t2 < T2; ++t2) {
      float* o = out + ((size_t)b * T2 + t2) * F2 * C;
      if (t2 >= len2[b]) {
        memset(o, 0, sizeof(float) * (size_t)F2 * C);
        continue;
      }
      const float* rows[3];
      for (int i = 0; i < 3; ++i) {
        const int t1 = 2 * t2 + i - 1;
        if (t1 < 0 || t1 >= T1) {
          rows[i] = nullptr;
          continue;
        }
        float* slot = ring + (size_t)(t1 % 3) * row;
        if (held[t1 % 3] != t1) {
          first_row(T, F, C, xb, t1, t1 < len1[b], w1, b1, slot);
          held[t1 % 3] = t1;
        }
        rows[i] = slot;
      }
      depthwise_row(F1, C, rows, wd, bd, o);
    }
  }
  free(ring);
  return 1;
}

// Depthwise 3x3, stride 2, padding 1 layer and its time mask.
// x: B x T x F x C. out: B x T' x F' x C.
extern "C" int sub_depthwise(int B, int T, int F, int C, const float* x,
                             const int* len, const float* w, const float* b,
                             float* out) {
  if (C % 16 || T < 1 || F < 1) return 0;
  const int To = (T - 1) / 2 + 1, Fo = (F - 1) / 2 + 1;
  const size_t row = (size_t)F * C;
  for (int i = 0; i < B; ++i) {
    for (int t = 0; t < To; ++t) {
      float* o = out + ((size_t)i * To + t) * Fo * C;
      if (t >= len[i]) {
        memset(o, 0, sizeof(float) * (size_t)Fo * C);
        continue;
      }
      const float* rows[3];
      for (int k = 0; k < 3; ++k) {
        const int ti = 2 * t + k - 1;
        rows[k] = ti < 0 || ti >= T ? nullptr : x + ((size_t)i * T + ti) * row;
      }
      depthwise_row(F, C, rows, w, b, o);
    }
  }
  return 1;
}

// Time mask, then SiLU, in place. x: B x T rows of width floats.
extern "C" int sub_mask_silu(int B, int T, int width, float* x, const int* len) {
  if (width % 16) return 0;
  for (int i = 0; i < B; ++i)
    for (int t = 0; t < T; ++t) {
      float* r = x + ((size_t)i * T + t) * width;
      if (t >= len[i]) {
        memset(r, 0, sizeof(float) * (size_t)width);
        continue;
      }
      for (int j = 0; j < width; j += 16)
        _mm512_storeu_ps(r + j, silu_ps(_mm512_loadu_ps(r + j)));
    }
  return 1;
}
