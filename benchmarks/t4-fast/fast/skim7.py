"""Skim T4 fast path, v7: v6 plus the word-boundary head on a side stream overlapping the greedy decode, a
per-bucket pipelined audio upload, and the fused CUDA subsampler front (cu/sub.cu)."""
import os
import sys
import threading
import time

import numpy as np
import torch

import kern_al
import kern_enc
import skim6
import skimfast as sf
import subk
from milk_asr import policy, runtime

if os.environ.get("SKIM_SUBK", "1") == "1":
    kern_enc.sub_conv01 = subk.sub_conv01
TIMES, tick, DEV, HALF = sf.TIMES, sf.tick, sf.DEV, sf.HALF


class Fast7(skim6.Fast6):
    def __init__(self, model_dir, compile=True):
        super().__init__(model_dir, compile)
        self.astream = torch.cuda.Stream()

    def _prep(self, total):
        if self._pin is None or self._pin.numel() < total:
            cap = int(total * 1.25) + 1
            self._pin = torch.empty(cap, dtype=torch.float32, pin_memory=True)
            self._gflat = torch.empty(cap, dtype=torch.float32, device=DEV)
        return self._gflat

    def _up(self, xs, starts, s, e):
        """Copy clips s..e (decode order) into the pinned buffer (4 threads), then their H2D copy (async)."""
        pn = self._pin.numpy()

        def cp(k):
            for j in range(s + k, e, 4):
                pn[starts[j]:starts[j] + len(xs[j])] = xs[j]

        list(self.pool.map(cp, range(4)))
        a, b = int(starts[s]), int(starts[e - 1] + len(xs[e - 1]))
        self._gflat[a:b].copy_(self._pin[a:b], non_blocking=True)

    @torch.inference_mode()
    def transcribe(self, wavs, timestamps=True, bucket=int(os.environ.get("SKIM_BUCKET", "64"))):
        t0 = time.perf_counter()
        n = len(wavs)
        order = sorted(range(n), key=lambda i: len(wavs[i]))
        buckets = [(s, min(s + bucket, n)) for s in range(0, n, bucket)]
        hop, sfac = self.p.feature_extractor.hop_length, self.p.subsampling_factor
        xs = [wavs[i] for i in order]
        lens = [len(x) for x in xs]
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
        flat = self._prep(int(sum(lens)))
        st_d = torch.from_numpy(starts).to(DEV)
        ln_d = torch.tensor(lens, dtype=torch.int32).to(DEV)
        parts, feat_l, lens_all, sfr_all = [], [], [], []
        for s, e in buckets:
            self._up(xs, starts, s, e)
            lc = lens[s:e]
            raw = kern_al.pad_rows(flat, st_d[s:e], ln_d[s:e], max(lc))
            feats, fm = self.front(raw, ln_d[s:e].long(), lc)
            t0 = tick("frontend", t0)
            z, T8 = self.enc.subsample(feats, fm)
            sfr = [l // hop for l in lc]
            el = [-(-f // sfac) for f in sfr]
            idx = torch.from_numpy(np.concatenate([np.arange(L) + j * T8 for j, L in enumerate(el)])).to(DEV)
            parts.append(self.enc.project(z, idx))
            t0 = tick("subsample", t0)
            feat_l.append((feats, fm))
            lens_all += el
            sfr_all += sfr
        meta = sf.Meta(lens_all, buckets, self.enc.heads, self.enc.hd)
        enc, kept = self.enc(torch.cat(parts), meta)
        t0 = tick("encoder", t0)
        l9, l19 = self.al.layers
        if timestamps:  # word-boundary head on a side stream, overlapping the greedy decode
            self.astream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.astream):
                Sdev = []
                for bi, (s, e) in enumerate(buckets):
                    feats, fm = feat_l[bi]
                    r0, r1, _, nb, Tb, _ = meta.buckets[bi]
                    Sdev.append(self.al.boundary_cl(kept[l19][r0:r1], meta.pidx[r0:r1], nb, Tb, feats, fm))
        offs = self.dec.set_cross(enc, lens_all)
        t0 = tick("cross", t0)
        toks, mlp, act = self.dec.greedy(offs, lens_all)
        t0 = tick("greedy", t0)
        p = self.p
        texts = [runtime.clean_text(t) for t in p.batch_decode(toks, skip_special_tokens=True)]
        first = []
        for j in range(n):
            first.append(dict(text=texts[j], mean_logprob=float(mlp[j]),
                              chunks=[dict(text=texts[j], frames=lens_all[j], capped=bool(act[j]))]))
        retry = [j for j in range(n) if policy.needs_beam(first[j])]
        result = [None] * n
        if not timestamps:
            beams = self._beam(retry, offs, lens_all) if retry else {}
            t0 = tick("beam", t0)
            for j, i in enumerate(order):
                sel = policy.select(p, first[j], beams.get(j))
                result[i] = (sel[0], sel[1], [])
            t0 = tick("text", t0)
            return result
        # beam retries on a side stream (own thread) while the main stream runs the boundary head
        box = {}
        self.bstream.wait_stream(torch.cuda.current_stream())

        def run_beam():
            with torch.inference_mode(), torch.cuda.stream(self.bstream):
                box["b"] = self._beam(retry, offs, lens_all) if retry else {}
                self.bstream.synchronize()

        old_si = sys.getswitchinterval()
        sys.setswitchinterval(0.0002)
        th = threading.Thread(target=run_beam)
        th.start()
        try:
            rset = set(retry)
            sel = [None] * n
            nr = [j for j in range(n) if j not in rset]
            for j in nr:
                sel[j] = policy.select(p, first[j], None)
            targets = dict(zip(nr, self.al.targets([sel[j][0] for j in nr])))
            t0 = tick("targets", t0)
            with torch.cuda.stream(self.astream):
                Sb = [S.cpu().numpy().astype(np.float64) for S in Sdev]
            t0 = tick("boundary_wait", t0)
            items = {}
            for bi, (s, e) in enumerate(buckets):
                rows = [j for j in range(s, e) if j not in rset]
                if rows:
                    items.update(self._items(rows, s, bi, buckets, meta, kept[l9], targets, feat_l, Sb[bi], lens_all,
                                             sfr_all))
            t0 = tick("align_gpu", t0)
            fut = self.pool.submit(self.al.run, [items[j] for j in nr])
            th.join()
        finally:
            sys.setswitchinterval(old_si)
        beams = box["b"]
        t0 = tick("beam_wait", t0)
        chunks = dict(zip(nr, fut.result()))
        t0 = tick("align_cpu", t0)
        if retry:
            for j in retry:
                sel[j] = policy.select(p, first[j], beams.get(j))
            targets.update(zip(retry, self.al.targets([sel[j][0] for j in retry])))
            ritems = {}
            for bi, (s, e) in enumerate(buckets):
                rows = [j for j in range(s, e) if j in rset]
                if rows:
                    ritems.update(self._items(rows, s, bi, buckets, meta, kept[l9], targets, feat_l, Sb[bi],
                                              lens_all, sfr_all))
            chunks.update(zip(retry, self.al.run([ritems[j] for j in retry])))
            t0 = tick("retry_align", t0)
        for j, i in enumerate(order):
            result[i] = (sel[j][0], sel[j][1], chunks[j])
        return result


def load(model_dir, compile=True):
    return Fast7(model_dir, compile=compile)
