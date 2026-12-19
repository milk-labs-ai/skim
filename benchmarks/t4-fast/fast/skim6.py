"""Skim T4 fast path, v6: INT8 encoder (enc8), channels-last word-boundary head, persistent pinned audio upload,
and the alignment stage overlapped with the beam retries (side CUDA stream) and with CPU work (targets, forced
alignment). Same weights, retry policy and outputs format as skimfast."""
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

import enc8
import kern_al
import skimfast as sf
from milk_asr import policy, runtime

sf.Encoder = enc8.Encoder8
TIMES, tick, DEV, HALF = sf.TIMES, sf.tick, sf.DEV, sf.HALF


def _taps(conv):
    """Conv1d weight [out, in, k] -> [k * in, out] (tap-major rows), for im2col GEMMs."""
    w = conv.weight.detach()
    return torch.cat([w[:, :, k].t() for k in range(w.shape[2])]).contiguous()


class Aligner6(sf.Aligner):
    HALO = 16  # >= 2 * max dilation

    def __init__(self, model, processor):
        super().__init__(model, processor)
        assert self.mel.kernel_size == (5,) and self.mel.padding == (2,) and self.mel.dilation == (1,)
        self.mel_w, self.mel_b = _taps(self.mel), self.mel.bias.detach()
        self.bl = []
        for blk in self.blocks:
            c = blk.conv
            assert c.kernel_size == (5,) and c.padding[0] == 2 * c.dilation[0] and 2 * c.dilation[0] <= self.HALO
            self.bl.append((blk.norm.weight.detach(), blk.norm.bias.detach(), blk.norm.eps, _taps(c),
                            c.bias.detach(), c.dilation[0], blk.pointwise_conv.weight.detach()[:, :, 0].t().contiguous(),
                            blk.pointwise_conv.bias.detach(), blk.activation))
        self.cls_w, self.cls_b = self.cls.weight.detach()[:, :, 0].t().contiguous(), self.cls.bias.detach()

    def _conv(self, x, w, b, d, R):
        """x [R, Cin] rows with zero halos; y[i] = b + sum_k x[i + (k - 2) d] @ w_k for i in [HALO, R - HALO)."""
        H = self.HALO
        col = torch.cat([x[H + (k - 2) * d: R - H + (k - 2) * d] for k in range(5)], 1)
        y = torch.empty(R, w.shape[1], device=DEV, dtype=HALF)
        y[:H].zero_()
        y[R - H:].zero_()
        torch.addmm(b, col, w, out=y[H:R - H])
        return y

    def boundary_cl(self, h19, pidx, nb, Tb, feats, fmask):
        """Aligner.boundary, channels-last with im2col GEMM convolutions. h19: this bucket's packed rows."""
        H = self.HALO
        Fn = feats.shape[1]
        Fp = Fn + 2 * H
        R = nb * Fp
        hp = h19.new_zeros(nb * Tb, h19.shape[1]).index_copy_(0, pidx, h19).view(nb, Tb, -1)
        hs = (F.linear(hp, self.ep_w, self.ep_b)[:, :, None] + self.sub).flatten(1, 2)
        if hs.shape[1] < Fn:
            hs = F.pad(hs, (0, 0, 0, Fn - hs.shape[1]))
        X0 = feats.new_zeros(nb, Fp, feats.shape[2])
        X0[:, H:H + Fn] = feats
        mel = self._conv(X0.view(R, -1), self.mel_w, self.mel_b, 1, R).view(nb, Fp, -1)
        C = mel.shape[2]
        x = torch.zeros(nb, Fp, C, device=DEV, dtype=HALF)
        x[:, H:H + Fn] = hs[:, :Fn] + mel[:, H:H + Fn]
        x = x.view(R, C)
        ok = torch.zeros(nb, Fp, device=DEV, dtype=torch.int8)
        ok[:, H:H + Fn] = fmask
        okf = ok.float()
        ok = ok.view(R)
        cnt = fmask.sum(-1).float() * C
        rs = torch.empty(R, device=DEV)
        xn = torch.empty_like(x)
        for gw, gb, eps, cw, cb, d, pw, pb, act in self.bl:
            kern_al.row_stat(x, rs)
            mean = (rs.view(nb, Fp) * okf).sum(1) / cnt
            mrow = mean.repeat_interleave(Fp)
            kern_al.row_stat(x, rs, mrow)
            var = (rs.view(nb, Fp) * okf).sum(1) / cnt
            std = torch.sqrt(var + eps).repeat_interleave(Fp)
            kern_al.norm_apply(x, mrow, std, ok, gw, gb, xn)
            y = act(self._conv(xn, cw, cb, d, R))
            x = x + torch.addmm(pb, y, pw)
        z = torch.addmm(self.cls_b, x, self.cls_w).view(nb, Fp, -1)[:, H:H + Fn] * fmask[..., None].to(HALF)
        return F.logsigmoid(z.float())


class Fast6(sf.Fast):
    def __init__(self, model_dir, compile=True):
        super().__init__(model_dir, compile)
        self.al = Aligner6(self.m, self.p)
        self.bstream = torch.cuda.Stream()
        self.pool = ThreadPoolExecutor(4)
        self._pin = None
        self._gflat = None

    def _upload(self, xs, starts, total):
        """Copy the clips (decode order) into one persistent pinned buffer, then one H2D copy."""
        if self._pin is None or self._pin.numel() < total:
            cap = int(total * 1.25) + 1
            self._pin = torch.empty(cap, dtype=torch.float32, pin_memory=True)
            self._gflat = torch.empty(cap, dtype=torch.float32, device=DEV)
        pn = self._pin.numpy()

        def cp(k):
            for j in range(k, len(xs), 4):
                pn[starts[j]:starts[j] + len(xs[j])] = xs[j]

        list(self.pool.map(cp, range(4)))
        self._gflat[:total].copy_(self._pin[:total], non_blocking=True)
        return self._gflat

    def _items(self, rows, s, bi, buckets, meta, kept9, targets, feat_l, Sb, lens_all, sfr_all):
        """Emissions for clips `rows` (decode-order indices) of bucket bi; returns their alignment items."""
        r0, r1, _, nb, Tb, _ = meta.buckets[bi]
        pidx = meta.pidx[r0:r1]
        h9 = kept9.new_zeros(nb * Tb, kept9.shape[1]).index_copy_(0, pidx, kept9[r0:r1]).view(nb, Tb, -1)
        loc = torch.tensor([j - s for j in rows], device=DEV)
        M = max([sum(len(ls) for _, ls in targets[j]) for j in rows] + [1]) + 1
        ids = np.full((len(rows), M), self.al.blank, np.int64)
        for r, j in enumerate(rows):
            lab = [l for _, ls in targets[j] for l in ls]
            ids[r, :len(lab)] = lab
        Em = self.al.emissions(h9[loc], torch.from_numpy(ids).to(DEV)).cpu().numpy()
        out = {}
        for r, j in enumerate(rows):
            lab_n = sum(len(ls) for _, ls in targets[j])
            nf = lens_all[j]
            E = np.concatenate([Em[r, :nf, :lab_n], Em[r, :nf, M - 1:M]], 1)
            sf_ = sfr_all[j]
            Sr = Sb[j - s]
            S = np.concatenate([Sr[:sf_], Sr[sf_ - 1:sf_]])
            out[j] = dict(words=targets[j], nfr=nf, sfr=sf_, E=E, S=S)
        return out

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
        flat = self._upload(xs, starts, int(sum(lens)))
        st_d = torch.from_numpy(starts).to(DEV)
        ln_d = torch.tensor(lens, dtype=torch.int32).to(DEV)
        parts, feat_l, lens_all, sfr_all = [], [], [], []
        for s, e in buckets:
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
            l9, l19 = self.al.layers
            Sdev = []
            for bi, (s, e) in enumerate(buckets):
                feats, fm = feat_l[bi]
                r0, r1, _, nb, Tb, _ = meta.buckets[bi]
                Sdev.append(self.al.boundary_cl(kept[l19][r0:r1], meta.pidx[r0:r1], nb, Tb, feats, fm))
            rset = set(retry)
            sel = [None] * n
            nr = [j for j in range(n) if j not in rset]
            for j in nr:
                sel[j] = policy.select(p, first[j], None)
            targets = dict(zip(nr, self.al.targets([sel[j][0] for j in nr])))
            t0 = tick("targets", t0)
            Sb = [S.cpu().numpy().astype(np.float64) for S in Sdev]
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
    return Fast6(model_dir, compile=compile)
