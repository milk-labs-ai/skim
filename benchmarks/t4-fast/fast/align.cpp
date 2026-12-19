// Batched CTC forced alignment (port of torchaudio's CPU forced_align) and word boundary placement.
#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
#include <thread>
#include <cstdint>

extern "C" int place(int n,int k,const double *s,const int *a,int *out,int w,int dur,double pen){
  if(k<=0 || n<=0 || w<0) return 0;
  int stride=2*w+1;
  std::vector<int> trace(k*stride),arg(n);
  std::vector<double> values(n),best(n);
  int prevL=0,prevR=0,last=0;
  for(int i=0;i<k;++i){
    int l=std::max(0,a[i]-w),r=std::min(n-1,a[i]+w);
    if(r<l)return 0;
    double top=-1e18;
    for(int j=l;j<=r;++j){
      double val=s[j*2+(i&1)]-pen*std::abs(j-a[i]);
      if(i){
        int q=std::min(prevR,j-((i&1)?dur:0));
        if(q<prevL || best[q]<-5e17)val=-1e18;
        else{val+=best[q];trace[i*stride+j-l]=arg[q];}
      }
      values[j]=val;
      if(val>top){top=val;last=j;}
    }
    if(top<-5e17)return 0;
    for(int j=l;j<=r;++j){
      if(j==l || values[j]>=best[j-1])arg[j]=j;
      else arg[j]=arg[j-1];
      best[j]=values[arg[j]];
    }
    prevL=l;prevR=r;
  }
  for(int i=k-1;i>=0;--i){out[i]=last;if(i)last=trace[i*stride+last-std::max(0,a[i]-w)];}
  return 1;
}

// E: [n_frames, L + 1] emissions, column L is the blank. ids: [L] label ids (equality only).
// split: each frame is used `split` times. state: [n_frames * split] output Viterbi states.
static int forced_align(int nfr, int split, int L, const float *E, const int *ids, std::vector<int> &state) {
  const float NEG = -std::numeric_limits<float>::infinity();
  const int T = nfr * split, S = 2 * L + 1;
  std::vector<float> alphas(2 * S, NEG);
  std::vector<int8_t> back((size_t)T * S, -1);
  int R = 0;
  for (int i = 1; i < L; i++) if (ids[i] == ids[i - 1]) ++R;
  if (T < L + R) return 0;
  auto em = [&](int t, int i) -> float { return E[(size_t)(t / split) * (L + 1) + ((i % 2 == 0) ? L : i / 2)]; };
  int start = T - (L + R) > 0 ? 0 : 1;
  int end = (S == 1) ? 1 : 2;
  for (int i = start; i < end; i++) alphas[i] = em(0, i);
  for (int t = 1; t < T; t++) {
    if (T - t <= L + R) {
      if ((start % 2 == 1) && ids[start / 2] != ids[start / 2 + 1]) start = start + 1;
      start = start + 1;
    }
    if (t <= L + R) {
      if (end % 2 == 0 && end < 2 * L && ids[end / 2 - 1] != ids[end / 2]) end = end + 1;
      end = end + 1;
    }
    int startloop = start;
    int cur = t % 2, prev = (t - 1) % 2;
    for (int j = 0; j < S; ++j) alphas[cur * S + j] = NEG;
    if (start == 0) {
      alphas[cur * S] = alphas[prev * S] + em(t, 0);
      back[(size_t)S * t] = 0;
      startloop += 1;
    }
    for (int i = startloop; i < end; i++) {
      float x0 = alphas[prev * S + i];
      float x1 = alphas[prev * S + i - 1];
      float x2 = NEG;
      if (i % 2 != 0 && i != 1 && ids[i / 2] != ids[i / 2 - 1]) x2 = alphas[prev * S + i - 2];
      float result;
      if (x2 > x1 && x2 > x0) { result = x2; back[(size_t)t * S + i] = 2; }
      else if (x1 > x0 && x1 > x2) { result = x1; back[(size_t)t * S + i] = 1; }
      else { result = x0; back[(size_t)t * S + i] = 0; }
      alphas[cur * S + i] = result + em(t, i);
    }
  }
  int idx1 = (T - 1) % 2;
  int ltr = (S == 1) ? 0 : (alphas[S * idx1 + S - 1] > alphas[S * idx1 + S - 2] ? S - 1 : S - 2);
  state.assign(T, 0);
  for (int t = T - 1; t > -1; t--) {
    state[t] = ltr;
    ltr -= back[(size_t)t * S + ltr];
  }
  return 1;
}

// Per clip c: nfr[c] head frames, nlab[c] labels with ids at lab + loff[c], emissions at E + eoff[c]
// ([nfr, nlab + 1] floats), nw[c] words with label counts at wl + woff[c], sfr[c] spectrogram frames and
// boundary scores at S + soff[c] ([sfr + 1, 2] doubles). Writes 2 boundaries per labeled word at out + aoff[c].
// status[c]: 1 ok, 0 too few frames, -1 infeasible placement.
extern "C" void align_batch(int nclips, const int *nfr, const int *nlab, const long long *loff, const int *lab,
                            const long long *eoff, const float *E, const int *nw, const long long *woff, const int *wl,
                            const int *sfr, const long long *soff, const double *S, const long long *aoff, int win,
                            int dur, double pen, int *out, int *status, int nthreads) {
  auto work = [&](int c0) {
    std::vector<int> state, span_s, span_e, anchors;
    for (int c = c0; c < nclips; c += nthreads) {
      int L = nlab[c], n = nfr[c];
      if (L == 0) { status[c] = 1; continue; }
      int R = 0;
      const int *ids = lab + loff[c];
      for (int i = 1; i < L; i++) if (ids[i] == ids[i - 1]) ++R;
      if (L + R > 2 * n) { status[c] = 0; continue; }
      int split = (L + R <= n) ? 1 : 2;
      if (!forced_align(n, split, L, E + eoff[c], ids, state)) { status[c] = 0; continue; }
      int step = 8 / split;
      span_s.assign(L, -1); span_e.assign(L, -1);
      for (int t = 0; t < (int)state.size(); t++) {
        int s = state[t];
        if (s % 2 == 1) {
          int j = s / 2;
          if (span_s[j] < 0) span_s[j] = step * t;
          span_e[j] = step * (t + 1);
        }
      }
      anchors.clear();
      int idx = 0;
      const int *w = wl + woff[c];
      for (int i = 0; i < nw[c]; i++) {
        if (w[i] > 0) {
          anchors.push_back(span_s[idx]);
          anchors.push_back(std::min(sfr[c], span_e[idx + w[i] - 1]));
          idx += w[i];
        }
      }
      int ok = place(sfr[c] + 1, (int)anchors.size(), S + soff[c], anchors.data(), out + aoff[c], win, dur, pen);
      status[c] = ok ? 1 : -1;
    }
  };
  std::vector<std::thread> ts;
  for (int i = 1; i < nthreads; i++) ts.emplace_back(work, i);
  work(0);
  for (auto &t : ts) t.join();
}
