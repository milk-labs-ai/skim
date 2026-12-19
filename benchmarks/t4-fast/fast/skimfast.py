"""Experimental fast offline Skim path for one Tesla T4 (FP16). Same weights and retry policy as SkimBatch."""
import ctypes as ct
import os
import subprocess
import tempfile
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from milk_asr import policy, runtime
from milk_asr.model import Skim
import kern
import kern_enc

HALF = torch.float16
DEV = "cuda"
TIMES = defaultdict(float)
PROFILE = os.environ.get("SKIM_PROFILE") == "1"


def tick(label, t0):
    if PROFILE:
        torch.cuda.synchronize()
        t = time.perf_counter()
        TIMES[label] += t - t0
        return t
    return t0


def lin(mod):
    """(W fp32 [out, in], b fp32 | None), folding the Hadamard rotation and input scale into W."""
    if isinstance(mod, runtime.PackedQuantPointwiseConv1d):
        mod = mod.proj
    if isinstance(mod, runtime.PackedQuantLinear):
        w = mod.dequantize(torch.float32).float()
        if mod.hadamard_block > 1 and w.shape[1] % mod.hadamard_block == 0:
            w = runtime._apply_block_hadamard(w, mod.hadamard_block)
        if mod.inv_scale is not None:
            w = w * mod.inv_scale.float()[None, :]
        return w, (None if mod.bias is None else mod.bias.detach().float())
    if isinstance(mod, torch.nn.Linear):
        return mod.weight.detach().float(), (None if mod.bias is None else mod.bias.detach().float())
    if isinstance(mod, torch.nn.Conv1d) and mod.kernel_size == (1,) and mod.groups == 1:
        return mod.weight.detach()[:, :, 0].float(), (None if mod.bias is None else mod.bias.detach().float())
    raise TypeError(type(mod))


def h16(x):
    return None if x is None else x.to(DEV, HALF).contiguous()


def cat_bias(bs, ws):
    if all(b is None for b in bs):
        return None
    return torch.cat([b if b is not None else torch.zeros(w.shape[0]) for b, w in zip(bs, ws)])


def rms(x, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def rope_tables(inv_freq, n):
    t = torch.arange(n, dtype=torch.float32, device=DEV)[:, None] * inv_freq.to(DEV).float()[None, :]
    emb = torch.cat((t, t), -1)
    return emb.cos().to(HALF), emb.sin().to(HALF)


def rot(x, cos, sin):
    h = x.shape[-1] // 2
    return x * cos + torch.cat((-x[..., h:], x[..., :h]), -1) * sin


class NS:
    pass


# ------------------------------------------------------------------------------------------- frontend
class Frontend:
    def __init__(self, fe):
        self.fe = fe
        self.window = torch.hann_window(fe.win_length, periodic=False, device=DEV)
        self.mel = fe.mel_filters.to(DEV).float()
        from transformers.models.cohere_asr import feature_extraction_cohere_asr as fx
        self.guard = fx.LOG_ZERO_GUARD_VALUE
        g = torch.Generator(device=DEV)
        g.manual_seed(1234)
        self.noise = torch.randn(2 * 176000 + 8, device=DEV, generator=g)

    def __call__(self, raw, lengths, lens_cpu):
        """raw [B, L] fp32 cuda zero-padded; lengths [B] long cuda. Returns fp16 features [B, F, 128], mask [B, F]."""
        f = self.fe
        B, L = raw.shape
        mask = torch.arange(L, device=DEV)[None, :] < lengths[:, None]
        if f.dither > 0:
            off = torch.tensor([(n * 7919) % 176000 for n in lens_cpu], device=DEV)
            noise = self.noise.unfold(0, L, 1)[off]
            raw = raw + f.dither * noise * mask
        x = torch.cat((raw[:, :1], raw[:, 1:] - f.preemphasis * raw[:, :-1]), 1).masked_fill_(~mask, 0)
        st = torch.stft(x, f.n_fft, hop_length=f.hop_length, win_length=f.win_length, window=self.window,
                        return_complex=True, pad_mode="constant")
        mag = torch.sqrt(torch.view_as_real(st).pow(2).sum(-1)).pow(2)
        mel = torch.log(torch.matmul(self.mel, mag) + self.guard).transpose(1, 2)  # [B, F, 128]
        frames = lengths // f.hop_length
        fm = torch.arange(mel.shape[1], device=DEV)[None, :] < frames[:, None]
        m3 = fm[:, :, None]
        valid = mel * m3
        mean = valid.sum(1, keepdim=True) / frames[:, None, None]
        var = ((valid - mean).square() * m3).sum(1, keepdim=True) / (frames - 1)[:, None, None]
        x = ((mel - mean) / (var.sqrt() + 1e-5)) * m3
        return x.to(HALF), fm


# ------------------------------------------------------------------------------------------- encoder
class Meta:
    """Packed-frame bookkeeping for one queue: clips in decode order, buckets of consecutive clips."""

    def __init__(self, el, buckets, H, D):
        el = np.asarray(el, np.int64)
        N = int(el.sum())
        starts = np.concatenate([[0], np.cumsum(el)[:-1]])
        pos = np.concatenate([np.arange(L) for L in el]).astype(np.int32)
        slen = np.repeat(el, el).astype(np.int32)
        base = np.zeros(N, np.int64)
        hs = np.zeros(N, np.int32)
        pidx = np.zeros(N, np.int64)
        bidx = np.zeros(N, np.int32)
        self.buckets = []
        off = 0
        for s, e in buckets:
            nb, Tb = e - s, int(el[s:e].max())
            r0, r1 = int(starts[s]), int(starts[e - 1] + el[e - 1])
            for i, c in enumerate(range(s, e)):
                rows = slice(int(starts[c]), int(starts[c] + el[c]))
                t = np.arange(el[c])
                base[rows] = off + (i * H * Tb) * D + t * D
                hs[rows] = Tb * D
                pidx[rows] = i * Tb + t
                bidx[rows] = i
            km = torch.arange(Tb, device=DEV)[None, :] < torch.from_numpy(el[s:e]).to(DEV)[:, None]
            self.buckets.append((r0, r1, off, nb, Tb, km[:, None, None, :]))
            off += nb * H * Tb * D
        self.flat = off
        self.N = N
        t = lambda a: torch.from_numpy(a).to(DEV)
        self.pos, self.slen, self.base, self.hs, self.pidx, self.bidx = map(t, (pos, slen, base, hs, pidx, bidx))


class Encoder:
    def __init__(self, enc, cfg, compile=True):
        self.cfg = cfg
        self.eps = cfg.rms_norm_eps
        sub = enc.subsampler
        convs = [m for m in sub.layers if isinstance(m, torch.nn.Conv2d)]
        assert len(convs) == 5 and convs[0].in_channels == 1
        for c in convs:
            assert c.kernel_size in ((3, 3), (1, 1)) and c.bias is not None
        for c in (convs[0], convs[1], convs[3]):
            assert c.kernel_size == (3, 3) and c.stride == (2, 2) and c.padding == (1, 1)
        assert convs[1].groups == convs[1].in_channels and convs[3].groups == convs[3].in_channels
        C = sub.channels
        self.C = C
        f = lambda t: t.detach().float()
        self.s_w0, self.s_b0 = h16(f(convs[0].weight).reshape(C, 9)), h16(f(convs[0].bias))
        self.s_w1, self.s_b1 = h16(f(convs[1].weight).reshape(C, 9)), h16(f(convs[1].bias))
        self.s_w2, self.s_b2 = h16(f(convs[2].weight)[:, :, 0, 0]), h16(f(convs[2].bias))
        self.s_w3, self.s_b3 = h16(f(convs[3].weight).reshape(C, 9)), h16(f(convs[3].bias))
        self.s_w4, self.s_b4 = h16(f(convs[4].weight)[:, :, 0, 0]), h16(f(convs[4].bias))
        w, b = lin(sub.linear)
        Fq = cfg.num_mel_bins // (sub.stride ** sub.num_layers)
        self.Fq = Fq
        w = w.view(w.shape[0], C, Fq).transpose(1, 2).reshape(w.shape[0], C * Fq)
        self.sub_w, self.sub_b = h16(w), h16(b)
        self.inv_freq = enc.rotary_emb.inv_freq
        self.cos, self.sin = rope_tables(self.inv_freq, 4096)
        self.layers = []
        for blk in enc.layers:
            L = NS()
            for tag, ff, nm in (("f1", blk.feed_forward1, blk.norm_feed_forward1),
                                ("f2", blk.feed_forward2, blk.norm_feed_forward2)):
                g = nm.weight.detach().float()
                wg, bg = lin(ff.gate_proj)
                wu, bu = lin(ff.up_proj)
                wd, bd = lin(ff.down_proj)
                setattr(L, tag + "_wgu", h16(torch.cat([wg, wu]) * g[None, :]))
                setattr(L, tag + "_bgu", h16(cat_bias([bg, bu], [wg, wu])))
                setattr(L, tag + "_wd", h16(wd * 0.5))
                setattr(L, tag + "_bd", h16(None if bd is None else bd * 0.5))
            at = blk.self_attn
            g = blk.norm_self_att.weight.detach().float()
            wq, bq = lin(at.q_proj)
            wk, bk = lin(at.k_proj)
            wv, bv = lin(at.v_proj)
            assert bq is None and bk is None and bv is None
            L.wqkv = h16(torch.cat([wq, wk, wv]) * g[None, :])
            L.qn, L.kn = h16(at.q_norm.weight.detach().float()), h16(at.k_norm.weight.detach().float())
            wo, bo = lin(at.o_proj)
            L.wo, L.bo = h16(wo), h16(bo)
            cv = blk.conv
            g = blk.norm_conv.weight.detach().float()
            w1, b1 = lin(cv.pointwise_conv1)
            L.wp1, L.bp1 = h16(w1 * g[None, :]), h16(b1)
            dw, bn = cv.depthwise_conv, cv.norm
            assert dw.kernel_size == (9,) and dw.padding == (4,)
            scale = bn.weight.detach().float() / torch.sqrt(bn.running_var.detach().float() + bn.eps)
            wdw = dw.weight.detach().float()[:, 0, :] * scale[:, None]
            bdw = (dw.bias.detach().float() if dw.bias is not None else 0) - bn.running_mean.detach().float()
            L.wdw = h16(wdw.t().contiguous())
            L.bdw = h16(bdw * scale + bn.bias.detach().float())
            w2, b2 = lin(cv.pointwise_conv2)
            L.wp2, L.bp2 = h16(w2), h16(b2)
            self.layers.append(L)
        self.out_w = h16(enc.out_norm.weight.detach().float())
        self.heads, self.hd = cfg.num_attention_heads, cfg.head_dim
        self.fq = int(os.environ.get("SKIM_FQ", "0"))  # simulate int8 per-token activations x per-channel weights
        if self.fq:
            Hm = torch.ones(1, 1)
            while Hm.shape[0] < 128:
                Hm = torch.cat([torch.cat([Hm, Hm], 1), torch.cat([Hm, -Hm], 1)], 0)
            Hm = (Hm / Hm.shape[0] ** 0.5).to(DEV)
            rot = os.environ.get("SKIM_FQ_ROT") == "1"
            r = lambda w: (w.view(w.shape[0], -1, 128) @ Hm).view(w.shape) if rot else w
            w4 = set(os.environ.get("SKIM_FQ_W4", "").split(","))  # weights quantized to 4 bits
            wg = int(os.environ.get("SKIM_FQ_WG", "0"))  # 4-bit weight group size along K (0: per channel)
            for L in self.layers:
                for nm in ("f1_wgu", "f1_wd", "wqkv", "wo", "wp1", "wp2", "f2_wgu", "f2_wd"):
                    w = r(getattr(L, nm).float())
                    wq = 7 if nm.split("_")[-1] in w4 else 127
                    if wq == 7 and wg:
                        wv = w.view(w.shape[0], -1, wg)
                        sc = wv.abs().amax(-1, keepdim=True) / wq
                        w = (torch.round(wv / sc).clamp(-wq, wq) * sc).view(w.shape)
                        setattr(L, nm, r(w).to(HALF))
                        continue
                    sc = w.abs().amax(1, keepdim=True) / wq
                    setattr(L, nm, r(torch.round(w / sc).clamp(-wq, wq) * sc).to(HALF))

    def subsample(self, feats, fmask):
        """feats [B, T0, 128] fp16 (zero past each clip). Returns pre-activation [B * T8, Fq * C] and T8."""
        B, T0, F0 = feats.shape
        C = self.C
        l0 = fmask.sum(-1).to(torch.int32)
        l2 = (l0 - 1) // 2 + 1
        l4 = (l2 - 1) // 2 + 1
        l8 = (l4 - 1) // 2 + 1
        T2 = (T0 - 1) // 2 + 1
        T4 = (T2 - 1) // 2 + 1
        T8 = (T4 - 1) // 2 + 1
        y = kern_enc.sub_conv01(feats.contiguous(), self.s_w0, self.s_b0, self.s_w1, self.s_b1, l2, l4, T2, T4)
        y = torch.addmm(self.s_b2, y.view(-1, C), self.s_w2.t()).view(B, T4, F0 // 4, C)
        y = kern_enc.sub_dw(y, self.s_w3, self.s_b3, l4, l8, T8)
        z = torch.addmm(self.s_b4, y.view(-1, C), self.s_w4.t())
        return z.view(B * T8, self.Fq * C), T8

    def project(self, z, idx):
        """SiLU on the valid frames of `z`, then the subsampler's linear: [len(idx), hidden]."""
        return torch.addmm(self.sub_b, kern_enc.gather_silu(z, idx), self.sub_w.t())

    def __call__(self, x, meta, keep=(9, 19)):
        """x [N, C] packed subsampler outputs. Returns final [N, C] (after out_norm) and kept hidden states."""
        N, C = x.shape
        H, D, eps = self.heads, self.hd, self.eps
        qmax = 2 ** (self.fq - 1) - 1 if self.fq else 0
        rot = os.environ.get("SKIM_FQ_ROT") == "1"
        skip = set(os.environ.get("SKIM_FQ_SKIP", "").split(","))
        if rot:
            Hm = torch.ones(1, 1)
            while Hm.shape[0] < 128:
                Hm = torch.cat([torch.cat([Hm, Hm], 1), torch.cat([Hm, -Hm], 1)], 0)
            Hm = (Hm / Hm.shape[0] ** 0.5).to(DEV)

        def fq(a, name=""):
            if not qmax or name in skip:
                return a
            v = a.float()
            if rot:
                v = (v.view(v.shape[0], -1, 128) @ Hm).view(v.shape)
            sc = v.abs().amax(-1, keepdim=True).clamp(min=1e-8) / qmax
            v = torch.round(v / sc).clamp(-qmax, qmax) * sc
            if rot:
                v = (v.view(v.shape[0], -1, 128) @ Hm).view(v.shape)
            return v.to(HALF)

        mm = lambda a, w, b, nm: torch.addmm(b, fq(a, nm), w.t()) if b is not None else torch.mm(fq(a, nm), w.t())
        h = torch.empty_like(x)
        kern_enc.bias_rms(x, None, h, eps)
        qf = torch.zeros(meta.flat, device=DEV, dtype=HALF)
        kf, vf = torch.zeros_like(qf), torch.zeros_like(qf)
        o = torch.empty_like(x)
        g = torch.empty_like(x)
        dsil = torch.empty_like(x)
        a = None
        kept = {}
        for i, L in enumerate(self.layers):
            for tag in ("f1", "f2"):
                if tag == "f2":
                    p = mm(h, L.wp1, L.bp1, "wp1")
                    kern_enc.glu(p, g)
                    kern_enc.dw_silu(g, L.wdw, L.bdw, meta.pos, meta.slen, dsil)
                    x.addmm_(fq(dsil, "wp2"), L.wp2.t())
                    kern_enc.bias_rms(x, L.bp2, h, eps)
                gu = mm(h, getattr(L, tag + "_wgu"), getattr(L, tag + "_bgu"), "wgu")
                if a is None:
                    a = torch.empty(N, gu.shape[1] // 2, device=DEV, dtype=HALF)
                kern.swiglu(gu, a)
                x.addmm_(fq(a, "wd"), getattr(L, tag + "_wd").t())
                kern_enc.bias_rms(x, getattr(L, tag + "_bd"), h, eps)
                if tag == "f1":
                    qkv = torch.mm(fq(h, "wqkv"), L.wqkv.t())
                    kern_enc.qkv_rope(qkv, L.qn, L.kn, self.cos, self.sin, meta.pos, meta.base, meta.hs, qf, kf, vf,
                                      eps, H, D)
                    for r0, r1, off, nb, Tb, km in meta.buckets:
                        sl = slice(off, off + nb * H * Tb * D)
                        ob = F.scaled_dot_product_attention(qf[sl].view(nb, H, Tb, D), kf[sl].view(nb, H, Tb, D),
                                                            vf[sl].view(nb, H, Tb, D), attn_mask=km)
                        kern_enc.gather_heads(ob, meta.bidx[r0:r1], meta.pos[r0:r1], o[r0:r1], H, D)
                    x.addmm_(fq(o, "wo"), L.wo.t())
                    kern_enc.bias_rms(x, L.bo, h, eps)
            if i + 1 in keep:
                kept[i + 1] = x.clone()
        return h * self.out_w, kept


# ------------------------------------------------------------------------------------------- decoder
class Decoder:
    """Folded FP16 decoder weights plus CUDA-graph decode steps over packed cross-attention memory."""

    def __init__(self, model, prompt, max_rows=256, max_frames=256 * 140, sizes=(256, 192, 128, 96, 64, 48, 32, 16, 8, 4),
                 beam_rows=128):
        d = model.model.decoder
        cfg = d.config
        self.eps = cfg.rms_norm_eps
        self.nh, self.nkv, self.hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.dm = cfg.hidden_size
        table = d.embed_tokens.shared.dequantize(torch.float32).float()
        self.emb = h16(table)
        assert getattr(model.proj_out, "bias", None) is None
        self.lm = h16(table * d.norm.weight.detach().float()[None, :])
        self.V = table.shape[0]
        wp, bp = lin(model.model.multi_modal_projector.linear)
        assert bp is None
        self.cos, self.sin = rope_tables(d.rotary_emb.inv_freq, 1024)
        self.layers = []
        kvx = []
        for ly in d.layers:
            L = NS()
            sa, ca, mlp = ly.self_attn, ly.encoder_attn, ly.mlp
            for m_ in (sa.q_proj, sa.k_proj, sa.v_proj, sa.o_proj, ca.q_proj, ca.k_proj, ca.v_proj, ca.o_proj,
                       mlp.gate_proj, mlp.up_proj, mlp.down_proj):
                assert lin(m_)[1] is None
            g = ly.input_layernorm.weight.detach().float()
            L.wqkv = h16(torch.cat([lin(sa.q_proj)[0], lin(sa.k_proj)[0], lin(sa.v_proj)[0]]) * g[None, :])
            L.qn, L.kn = h16(sa.q_norm.weight.detach().float()), h16(sa.k_norm.weight.detach().float())
            L.wo = h16(lin(sa.o_proj)[0])
            g = ly.post_attention_layernorm.weight.detach().float()
            L.wcq = h16(lin(ca.q_proj)[0] * g[None, :])
            L.cqn, L.ckn = h16(ca.q_norm.weight.detach().float()), h16(ca.k_norm.weight.detach().float())
            L.wco = h16(lin(ca.o_proj)[0])
            kvx += [lin(ca.k_proj)[0] @ wp, lin(ca.v_proj)[0] @ wp]
            g = ly.final_layernorm.weight.detach().float()
            L.wgu = h16(torch.cat([lin(mlp.gate_proj)[0], lin(mlp.up_proj)[0]]) * g[None, :])
            L.wd = h16(lin(mlp.down_proj)[0])
            self.layers.append(L)
        self.wkvx = h16(torch.cat(kvx))  # [n_layers * 2 * dm, enc_dim]
        self.dfq = os.environ.get("SKIM_DFQ") == "1"
        if self.dfq:
            Hm = torch.ones(1, 1)
            while Hm.shape[0] < 128:
                Hm = torch.cat([torch.cat([Hm, Hm], 1), torch.cat([Hm, -Hm], 1)], 0)
            self.Hm = (Hm / Hm.shape[0] ** 0.5).to(DEV)
            skip = set(os.environ.get("SKIM_DFQ_SKIP", "").split(","))
            self.dskip = skip

            def qw(w):
                wf = w.float()
                wr = (wf.view(wf.shape[0], -1, 128) @ self.Hm).view(wf.shape)
                sc = wr.abs().amax(1, keepdim=True).clamp(min=1e-12) / 127
                wr = torch.round(wr / sc).clamp(-127, 127) * sc
                return (wr.view(wf.shape[0], -1, 128) @ self.Hm).view(wf.shape).to(HALF).contiguous()
            for L in self.layers:
                for nm in ("wqkv", "wo", "wcq", "wco", "wgu", "wd"):
                    if nm not in skip:
                        setattr(L, nm, qw(getattr(L, nm)))
            if "lm" not in skip:
                self.lm = qw(self.lm)
        self.P = len(prompt)
        self.limit = 448
        self.smax = self.P + self.limit
        self.pad, self.eos = 2, 3
        R, dm, nh, nkv, hd = max_rows, self.dm, self.nh, self.nkv, self.hd
        e = lambda *s, dt=HALF: torch.zeros(*s, device=DEV, dtype=dt)
        self.x, self.h, self.y, self.cq = e(R, dm), e(R, dm), e(R, dm), e(R, dm)
        self.qkv, self.q, self.o = e(R, (nh + 2 * nkv) * hd), e(R, nh, hd), e(R, nh * hd)
        self.ff = self.layers[0].wd.shape[1]
        self.gu, self.a = e(R, 2 * self.ff), e(R, self.ff)
        self.z = e(R, self.V)
        nL = len(self.layers)
        self.cache = e(2 * nL, R, nkv, self.smax, hd)
        self.kc = [self.cache[2 * i] for i in range(nL)]
        self.vc = [self.cache[2 * i + 1] for i in range(nL)]
        # beam search state (K beams per clip, up to beam_rows rows)
        K, Lg = 4, self.limit + 1
        self.K = K
        self.beam_rows = beam_rows
        nbm = beam_rows // K
        self.scratch = e(2 * nL, beam_rows, nkv, self.smax, hd)
        self.rseq = torch.full((nbm, K, Lg), self.pad, device=DEV, dtype=torch.long)
        self.fseq = torch.full((nbm, K, Lg), self.pad, device=DEV, dtype=torch.long)
        self.rsc = e(nbm, K, dt=torch.float32)
        self.fsc = e(nbm, K, dt=torch.float32)
        self.flen = e(nbm, K, dt=torch.long)
        self.ffin = e(nbm, K, dt=torch.bool)
        self.unsat = e(nbm, 1, dt=torch.bool)
        self.glen = e(1, dt=torch.long)
        self.bdone = e(1, dt=torch.bool)
        self.topmask = torch.cat([torch.ones(K, dtype=torch.bool), torch.zeros(K, dtype=torch.bool)]).to(DEV)
        self.beam_sizes = [b for b in sorted(sizes, reverse=True) if b <= beam_rows and b % K == 0]
        self.kv = e(max_frames, len(self.layers) * 2 * nh * hd)
        self.max_frames = max_frames
        self.off = e(R, dt=torch.int32)
        self.ln = torch.ones(R, device=DEV, dtype=torch.int32)
        self.toks = torch.full((R, self.limit + 1), self.pad, device=DEV, dtype=torch.long)
        self.act = e(R, dt=torch.int8)
        self.tot, self.cnt = e(R, dt=torch.float32), e(R, dt=torch.float32)
        self.pos = e(1, dt=torch.int32)
        self.prompt = torch.tensor(prompt + [0], device=DEV, dtype=torch.long)
        self.sizes = sorted(sizes, reverse=True)
        self.max_rows = R
        self.graphs = {}

    def _fq(self, a, nm):
        if not self.dfq or nm in self.dskip:
            return a
        v = a.float()
        v = (v.view(v.shape[0], -1, 128) @ self.Hm).view(v.shape)
        sc = v.abs().amax(-1, keepdim=True).clamp(min=1e-8) / 127
        v = torch.round(v / sc).clamp(-127, 127) * sc
        return (v.view(v.shape[0], -1, 128) @ self.Hm).view(v.shape).to(HALF)

    # ---- one decode step over rows [:B]; force=True feeds the next prompt token instead of choosing one
    def _step(self, B, force, beam=False):
        eps, nh, nkv, hd = self.eps, self.nh, self.nkv, self.hd
        scale = hd ** -0.5
        x, h, y = self.x[:B], self.h[:B], self.y[:B]
        for i, L in enumerate(self.layers):
            kern.add_rms(x, None if i == 0 else y, h, eps)
            torch.mm(self._fq(h, 'wqkv'), L.wqkv.t(), out=self.qkv[:B])
            kern.qkv_post(self.qkv[:B], L.qn, L.kn, self.cos, self.sin, self.pos, self.q[:B], self.kc[i][:B],
                          self.vc[i][:B], eps, nh, nkv, hd)
            kern.attn_self(self.q[:B], self.kc[i][:B], self.vc[i][:B], self.pos, self.o[:B], nh, nkv, hd, scale)
            torch.mm(self._fq(self.o[:B], 'wo'), L.wo.t(), out=y)
            kern.add_rms(x, y, h, eps)
            torch.mm(self._fq(h, 'wcq'), L.wcq.t(), out=self.cq[:B])
            kern.attn_cross(self.cq[:B], L.cqn, self.kv, i, self.off[:B], self.ln[:B], self.o[:B], eps, scale, nh, hd)
            torch.mm(self._fq(self.o[:B], 'wco'), L.wco.t(), out=y)
            kern.add_rms(x, y, h, eps)
            torch.mm(self._fq(h, 'wgu'), L.wgu.t(), out=self.gu[:B])
            kern.swiglu(self.gu[:B], self.a[:B])
            torch.mm(self._fq(self.a[:B], 'wd'), L.wd.t(), out=y)
        kern.add_rms(x, y, h, eps)
        if force:
            kern.force_emb(self.prompt, self.pos, self.emb, x)
        elif beam:
            self._beam_head(B)
        else:
            torch.mm(self._fq(h, 'lm'), self.lm.t(), out=self.z[:B])
            kern.greedy_head(self.z[:B], self.act[:B], self.tot[:B], self.cnt[:B], self.toks[:B], self.pos, self.P,
                             self.emb, x, self.pad, self.eos)
        self.pos.add_(1)

    def capture(self):
        """Capture one decode step per batch size: greedy, prompt (forced) and beam steps."""
        modes = [(B, "greedy") for B in self.sizes] + [(B, "force") for B in self.sizes]
        modes += [(B, "beam") for B in self.beam_sizes]
        for B, mode in modes:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self.pos.fill_(0 if mode == "force" else self.P - 1)
                    self.glen.zero_()
                    self._step(B, mode == "force", mode == "beam")
            torch.cuda.current_stream().wait_stream(s)
            self.pos.fill_(0 if mode == "force" else self.P - 1)
            self.glen.zero_()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._step(B, mode == "force", mode == "beam")
            self.graphs[(B, mode)] = g
        torch.cuda.synchronize()

    # ---- beam search, equivalent to transformers' vectorized beam search (num_beams=4, length_penalty=1.0,
    # early_stopping=False, no logits processors), one step for nb = B // K clips
    def _beam_head(self, B):
        K, V, Lg = self.K, self.V, self.limit + 1
        nb = B // K
        h = self.h[:B]
        z = self.z[:B]
        torch.mm(self._fq(h, 'lm'), self.lm.t(), out=z)
        lp = torch.log_softmax(z.float(), -1).view(nb, K, V) + self.rsc[:nb, :, None]
        tv, ti = lp.view(nb, K * V).topk(2 * K)
        tb = ti // V
        tt = ti % V
        tseq = self.rseq[:nb].gather(1, tb[:, :, None].expand(nb, 2 * K, Lg))
        tseq.scatter_(2, self.glen.view(1, 1, 1).expand(nb, 2 * K, 1), tt[:, :, None])
        hit = (tt == self.eos) | (self.glen + 1 >= self.limit)
        trl = tv + hit.float() * -1.0e9
        ni = trl.topk(K)[1]
        self.rseq[:nb] = tseq.gather(1, ni[:, :, None].expand(nb, K, Lg))
        self.rsc[:nb] = trl.gather(1, ni)
        parent = tb.gather(1, ni)
        newtok = tt.gather(1, ni)
        just = hit & self.topmask[None, :]
        fl = tv / (self.glen + 1).float()
        fl = fl + (~self.unsat[:nb]).float() * -1.0e9
        fl = fl + (~just).float() * -1.0e9
        msc = torch.cat((self.fsc[:nb], fl), 1)
        mi = msc.topk(K)[1]
        mseq = torch.cat((self.fseq[:nb], tseq), 1)
        self.fseq[:nb] = mseq.gather(1, mi[:, :, None].expand(nb, K, Lg))
        self.fsc[:nb] = msc.gather(1, mi)
        mlen = torch.cat((self.flen[:nb], (self.glen + 1).expand(nb, 2 * K)), 1)
        self.flen[:nb] = mlen.gather(1, mi)
        self.ffin[:nb] = torch.cat((self.ffin[:nb], just), 1).gather(1, mi)
        self.glen.add_(1)
        best = self.rsc[:nb, :1] / self.glen.float()
        worst = torch.where(self.ffin[:nb], self.fsc[:nb].min(1, keepdim=True)[0], -1.0e9)
        self.unsat[:nb] &= (best > worst).any(-1, keepdim=True)
        self.bdone.copy_((~self.unsat[:nb].any()) | hit.all())
        src = (torch.arange(nb, device=DEV)[:, None] * K + parent).view(-1).to(torch.int32)
        kern.gather_kv(self.cache, self.scratch, src, self.pos, B)
        self.x[:B] = self.emb[newtok.view(-1)]

    def beam(self, offs, lens, check=4):
        """Beam search for clips with cross memory at offs/lens. Returns (best tokens [n, Lg], gen length [n]) on cpu."""
        K = self.K
        n = len(lens)
        nbm = self.beam_rows // K
        toks, glens = [], []
        for c0 in range(0, n, nbm):
            o, l_ = offs[c0:c0 + nbm], lens[c0:c0 + nbm]
            m = len(l_)
            B = next(s for s in reversed(self.beam_sizes) if s >= m * K)
            nb = B // K
            self.off[:B].zero_()
            self.ln[:B].fill_(1)
            self.off[:m * K].copy_(torch.from_numpy(np.repeat(np.asarray(o, np.int32), K)))
            self.ln[:m * K].copy_(torch.from_numpy(np.repeat(np.asarray(l_, np.int32), K)))
            self.rseq[:nb].fill_(self.pad)
            self.fseq[:nb].fill_(self.pad)
            self.rsc[:nb].fill_(-1.0e9)
            self.rsc[:nb, 0] = 0.0
            self.fsc[:nb].fill_(-1.0e9)
            self.flen[:nb].zero_()
            self.ffin[:nb].zero_()
            self.unsat[:nb].zero_()
            self.unsat[:m].fill_(True)
            self.glen.zero_()
            self.x[:B].copy_(self.emb[self.prompt[0]].expand(B, -1))
            self.pos.fill_(0)
            g = self.graphs[(B, "force")]
            for _ in range(self.P - 1):
                g.replay()
            g = self.graphs[(B, "beam")]
            steps = 0
            while steps < self.limit:
                for _ in range(min(check, self.limit - steps)):
                    g.replay()
                steps += check
                if bool(self.bdone):
                    break
            toks.append(self.fseq[:m, 0].cpu())
            glens.append(self.flen[:m, 0].cpu())
        return torch.cat(toks), torch.cat(glens)

    def set_cross(self, enc_packed, lens):
        """enc_packed [N, enc_dim] valid encoder frames, clips in decode order with lengths `lens`."""
        N = enc_packed.shape[0]
        assert N <= self.max_frames
        kv = self.kv[:N]
        torch.mm(enc_packed, self.wkvx.t(), out=kv)
        for i, L in enumerate(self.layers):
            kern.rms_heads_inplace(kv, L.ckn, i * 2 * self.nh * self.hd, self.nh, self.hd, self.eps)
        return np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int32)

    def greedy(self, offs, lens, check=4):
        """Greedy decode all clips. Returns tokens [n, limit+1] (cpu), mean logprob [n], still-active [n]."""
        n = len(lens)
        B = next(s for s in reversed(self.sizes) if s >= n)
        assert n <= self.max_rows
        P = self.P
        self.off[:B].zero_()
        self.ln[:B].fill_(1)
        self.off[:n].copy_(torch.from_numpy(offs))
        self.ln[:n].copy_(torch.from_numpy(np.asarray(lens, dtype=np.int32)))
        self.act[:B].zero_()
        self.act[:n].fill_(1)
        self.tot[:B].zero_()
        self.cnt[:B].zero_()
        self.toks[:B].fill_(self.pad)
        self.x[:B].copy_(self.emb[self.prompt[0]].expand(B, -1))
        self.pos.fill_(0)
        g = self.graphs[(B, "force")]
        for _ in range(P - 1):
            g.replay()
        rowmap = torch.arange(B, device=DEV)  # current row -> clip index (>= n is padding)
        out_toks = torch.full((n, self.limit + 1), self.pad, dtype=torch.long, device=DEV)
        out_tot = torch.zeros(n, device=DEV)
        out_cnt = torch.zeros(n, device=DEV)
        out_act = torch.zeros(n, device=DEV, dtype=torch.int8)
        steps = 0
        while True:
            g = self.graphs[(B, "greedy")]
            for _ in range(check):
                g.replay()
            steps += check
            na = int(self.act[:B].sum())
            if na == 0 or steps >= self.limit:
                break
            nb = next(s for s in reversed(self.sizes) if s >= na)
            if nb < B:
                self._save(rowmap, B, n, out_toks, out_tot, out_cnt, out_act)
                keep = torch.nonzero(self.act[:B]).squeeze(1)
                if keep.numel() < nb:
                    rest = torch.nonzero(self.act[:B] == 0).squeeze(1)[: nb - keep.numel()]
                    keep = torch.cat([keep, rest])
                self._compact(keep, B)
                rowmap = rowmap[keep]
                B = nb
        self._save(rowmap, B, n, out_toks, out_tot, out_cnt, out_act)
        return out_toks.cpu(), (out_tot / out_cnt.clamp(min=1)).cpu(), out_act.cpu()

    def _save(self, rowmap, B, n, out_toks, out_tot, out_cnt, out_act):
        real = rowmap < n
        idx = rowmap[real]
        out_toks[idx] = self.toks[:B][real]
        out_tot[idx] = self.tot[:B][real]
        out_cnt[idx] = self.cnt[:B][real]
        out_act[idx] = self.act[:B][real]

    def _compact(self, keep, B):
        m = keep.numel()
        p = int(self.pos.item()) + 1
        for buf in (self.x, self.off, self.ln, self.toks, self.act, self.tot, self.cnt):
            buf[:m] = buf[:B][keep]
        for i in range(len(self.layers)):
            self.kc[i][:m, :, :p] = self.kc[i][:B][keep, :, :p]
            self.vc[i][:m, :, :p] = self.vc[i][:B][keep, :, :p]


# ------------------------------------------------------------------------------------------- alignment
class Aligner:
    def __init__(self, model, processor):
        ah = model.alignment_head
        cfg = ah.config
        self.p = processor
        head = ah.word_timestamp_head[str(cfg.word_timestamp_layer)]
        self.ctc_w = head.weight.detach()[:, :, 0].float().to(DEV)  # [V, 768]
        self.ctc_b = head.bias.detach().float().to(DEV)
        pr = ah.projector
        self.ep_w, self.ep_b = h16(pr.encoder_projection.weight.detach().float()), h16(pr.encoder_projection.bias.detach().float())
        self.sub = h16(pr.subframe_embeddings.detach().float())
        self.mel = pr.mel_projection.to(DEV, HALF)
        self.blocks = [b.to(DEV, HALF) for b in ah.word_boundary_head.blocks]
        self.cls = ah.word_boundary_head.classifier.to(DEV, HALF)
        self.layers = (cfg.word_timestamp_layer + 1, cfg.word_boundary_layer + 1)
        self.blank = processor.alignment_tokenizer.convert_tokens_to_ids(processor.word_start_token)
        self.win = processor.word_boundary_window_frames
        self.dur = processor.word_boundary_min_duration_frames
        self.pen = processor.word_boundary_penalty
        self.hop = processor.feature_extractor.hop_length / processor.feature_extractor.sampling_rate
        self.sf = processor.subsampling_factor
        src = Path(__file__).with_name("align.cpp")
        self._tmp = tempfile.TemporaryDirectory()
        lib = Path(self._tmp.name) / "align.so"
        subprocess.run(["g++", "-O3", "-ffp-contract=off", "-fPIC", "-shared", "-pthread", str(src), "-o", str(lib)], check=True)
        self.lib = ct.CDLL(str(lib))
        self.lib.align_batch.restype = None
        from tokenizers import pre_tokenizers
        self.splitter = pre_tokenizers.Metaspace(replacement=processor.word_start_token, prepend_scheme="never", split=True)
        self.normalizer = processor.tokenizer.backend_tokenizer.normalizer
        self.atok = processor.alignment_tokenizer.backend_tokenizer

    def targets(self, texts):
        """Per text: list of (word, labels). Batched version of processor._alignment_targets(text, 'en')."""
        p = self.p
        per_text = []
        uniq = {}
        for t in texts:
            norm = self.normalizer.normalize_str(t) if self.normalizer is not None else t
            pieces = [w for w, _ in self.splitter.pre_tokenize_str(norm)]
            per_text.append(pieces)
            for w in pieces:
                uniq.setdefault(w, None)
        keys = list(uniq)
        words = [p.tokenizer.convert_tokens_to_string([w]) for w in keys]
        folded = [unicodedata.normalize("NFKC", w).casefold() for w in words]
        enc = self.atok.encode_batch(folded, add_special_tokens=False) if folded else []
        for k, w, e in zip(keys, words, enc):
            uniq[k] = (w, [i for i in e.ids if i != self.blank])
        return [[uniq[w] for w in pieces] for pieces in per_text]

    def boundary(self, h19, feats, fmask):
        """Word boundary logits [B, F, 2] (log-sigmoid, fp32)."""
        Fn = feats.shape[1]
        hs = F.linear(h19, self.ep_w, self.ep_b)[:, :, None] + self.sub
        hs = hs.flatten(1, 2)
        if hs.shape[1] < Fn:
            hs = F.pad(hs, (0, 0, 0, Fn - hs.shape[1]))
        x = hs[:, :Fn].transpose(1, 2) + self.mel(feats.transpose(1, 2))
        pm = fmask[:, None, :].to(HALF)
        cnt = fmask.sum(-1).float() * x.shape[1]
        for blk in self.blocks:
            xf = x.float() * pm
            mean = xf.sum((1, 2)) / cnt
            var = ((xf - mean[:, None, None]) ** 2 * pm).sum((1, 2)) / cnt
            xn = (x.float() - mean[:, None, None]) / torch.sqrt(var[:, None, None] + blk.norm.eps)
            xn = xn * blk.norm.weight.float()[None, :, None] + blk.norm.bias.float()[None, :, None]
            xn = (xn * pm).to(HALF)
            x = x + blk.pointwise_conv(blk.activation(blk.conv(xn)))
        z = self.cls(x).transpose(1, 2) * fmask[..., None].to(HALF)
        return F.logsigmoid(z.float())

    def emissions(self, h9, ids_pad):
        """h9 [B, T, 768] fp16, ids_pad [B, M] long -> [B, T, M] fp32 raw CTC logits of those classes."""
        w = self.ctc_w[ids_pad]  # [B, M, 768]
        return torch.baddbmm(self.ctc_b[ids_pad][:, None, :], h9.float(), w.transpose(1, 2))

    def run(self, items):
        """items: list of dicts with words, nfr, sfr, E (np [nfr, L+1] fp32), S (np [sfr+1, 2] f64). Returns chunks."""
        n = len(items)
        nfr = np.array([it["nfr"] for it in items], np.int32)
        labs = [np.array([l for _, ls in it["words"] for l in ls], np.int32) for it in items]
        nlab = np.array([len(x) for x in labs], np.int32)
        loff = np.concatenate([[0], np.cumsum(nlab)[:-1]]).astype(np.int64)
        lab = np.concatenate(labs + [np.zeros(1, np.int32)])
        Es = [np.ascontiguousarray(it["E"], np.float32).ravel() for it in items]
        eoff = np.concatenate([[0], np.cumsum([e.size for e in Es])[:-1]]).astype(np.int64)
        E = np.concatenate(Es + [np.zeros(1, np.float32)])
        wls = [np.array([len(ls) for _, ls in it["words"]], np.int32) for it in items]
        nw = np.array([len(x) for x in wls], np.int32)
        woff = np.concatenate([[0], np.cumsum(nw)[:-1]]).astype(np.int64)
        wl = np.concatenate(wls + [np.zeros(1, np.int32)])
        sfr = np.array([it["sfr"] for it in items], np.int32)
        Ss = [np.ascontiguousarray(it["S"], np.float64).ravel() for it in items]
        soff = np.concatenate([[0], np.cumsum([s.size for s in Ss])[:-1]]).astype(np.int64)
        S = np.concatenate(Ss + [np.zeros(1)])
        na = np.array([2 * int((w > 0).sum()) for w in wls], np.int64)
        aoff = np.concatenate([[0], np.cumsum(na)[:-1]]).astype(np.int64)
        out = np.zeros(max(int(na.sum()), 1), np.int32)
        status = np.zeros(n, np.int32)
        P = lambda a: a.ctypes.data_as(ct.c_void_p)
        self.lib.align_batch(ct.c_int(n), P(nfr), P(nlab), P(loff), P(lab), P(eoff), P(E), P(nw), P(woff), P(wl),
                             P(sfr), P(soff), P(S), P(aoff), ct.c_int(self.win), ct.c_int(self.dur),
                             ct.c_double(self.pen), P(out), P(status), ct.c_int(3))
        hop = self.hop
        res = []
        for c, it in enumerate(items):
            if status[c] != 1:
                raise ValueError("alignment")
            b = out[aoff[c]:aoff[c] + na[c]].reshape(-1, 2).tolist()
            ws = [w for w, ls in it["words"] if ls]
            res.append([{"text": w, "timestamp": (round(0.0 + l * hop, 2), round(0.0 + h_ * hop, 2))}
                        for w, (l, h_) in zip(ws, b)])
        return res


# ------------------------------------------------------------------------------------------- pipeline
class Fast:
    def __init__(self, model_dir, compile=True):
        eng = Skim(device="cpu", model_id=model_dir, local_files_only=True)
        self.m, self.p = eng.model, eng.processor
        cfg = self.m.config
        self.prompt = runtime._prepare_model_inputs(self.p, [np.zeros(16000, dtype=np.float32)], torch.device("cpu"),
                                                    torch.float32)[0]["decoder_input_ids"][0].tolist()
        with torch.inference_mode():
            self.front = Frontend(self.p.feature_extractor)
            self.enc = Encoder(self.m.model.encoder, cfg.encoder_config, compile=compile)
            self.dec = Decoder(self.m, self.prompt)
            self.dec.capture()
            self.al = Aligner(self.m, self.p)

    @torch.inference_mode()
    def transcribe(self, wavs, timestamps=True, bucket=64):
        t0 = time.perf_counter()
        n = len(wavs)
        order = sorted(range(n), key=lambda i: len(wavs[i]))
        buckets = [(s, min(s + bucket, n)) for s in range(0, n, bucket)]
        hop, sf = self.p.feature_extractor.hop_length, self.p.subsampling_factor
        parts, feat_l, lens_all, sfr_all = [], [], [], []
        for s, e in buckets:
            xs = [wavs[i] for i in order[s:e]]
            lc = [len(x) for x in xs]
            buf = torch.zeros((len(xs), max(lc)), dtype=torch.float32, pin_memory=True)
            bn = buf.numpy()
            for j, x in enumerate(xs):
                bn[j, :len(x)] = x
            raw = buf.to(DEV, non_blocking=True)
            ln = torch.tensor(lc).to(DEV, non_blocking=True)
            feats, fm = self.front(raw, ln, lc)
            t0 = tick("frontend", t0)
            z, T8 = self.enc.subsample(feats, fm)
            sfr = [l // hop for l in lc]
            el = [-(-f // sf) for f in sfr]
            idx = torch.from_numpy(np.concatenate([np.arange(L) + j * T8 for j, L in enumerate(el)])).to(DEV)
            parts.append(self.enc.project(z, idx))
            t0 = tick("subsample", t0)
            feat_l.append((feats, fm))
            lens_all += el
            sfr_all += sfr
        meta = Meta(lens_all, buckets, self.enc.heads, self.enc.hd)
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
            capped = bool(act[j])
            first.append(dict(text=texts[j], mean_logprob=float(mlp[j]),
                              chunks=[dict(text=texts[j], frames=lens_all[j], capped=capped)]))
        retry = [j for j in range(n) if policy.needs_beam(first[j])]
        beams = self._beam(retry, offs, lens_all) if retry else {}
        t0 = tick("beam", t0)
        selected = [policy.select(p, first[j], beams.get(j)) for j in range(n)]
        result = [None] * n
        if not timestamps:
            for j, i in enumerate(order):
                result[i] = (selected[j][0], selected[j][1], [])
            t0 = tick("text", t0)
            return result
        targets = self.al.targets([t for t, _ in selected])
        t0 = tick("targets", t0)
        items = []
        l9, l19 = self.al.layers
        for bi, (s, e) in enumerate(buckets):
            feats, fm = feat_l[bi]
            r0, r1, _, nb, Tb, _ = meta.buckets[bi]
            pidx = meta.pidx[r0:r1]
            pad = lambda h: h.new_zeros(nb * Tb, h.shape[1]).index_copy_(0, pidx, h[r0:r1]).view(nb, Tb, -1)
            rows = list(range(s, e))
            M = max([sum(len(ls) for _, ls in targets[j]) for j in rows] + [1]) + 1
            ids = np.full((len(rows), M), self.al.blank, np.int64)
            for r, j in enumerate(rows):
                lab = [l for _, ls in targets[j] for l in ls]
                ids[r, :len(lab)] = lab
            Em = self.al.emissions(pad(kept[l9]), torch.from_numpy(ids).to(DEV)).cpu().numpy()
            Sb = self.al.boundary(pad(kept[l19]), feats, fm).cpu().numpy().astype(np.float64)
            for r, j in enumerate(rows):
                lab_n = sum(len(ls) for _, ls in targets[j])
                nf = lens_all[j]
                E = np.concatenate([Em[r, :nf, :lab_n], Em[r, :nf, M - 1:M]], 1)
                sf_ = sfr_all[j]
                S = np.concatenate([Sb[r, :sf_], Sb[r, sf_ - 1:sf_]])
                items.append(dict(words=targets[j], nfr=nf, sfr=sf_, E=E, S=S))
        t0 = tick("align_gpu", t0)
        chunks = self.al.run(items)
        t0 = tick("align_cpu", t0)
        for j, i in enumerate(order):
            result[i] = (selected[j][0], selected[j][1], chunks[j])
        t0 = tick("output", t0)
        return result

    def _beam(self, retry, offs, lens_all):
        """Beam retries on the decoder's packed cross memory, as `_t4.rebeam` (one HF generate call) returns them."""
        seq, glen = self.dec.beam([int(offs[j]) for j in retry], [lens_all[j] for j in retry])
        p = self.p
        texts = [runtime.clean_text(t) for t in p.batch_decode(seq, skip_special_tokens=True)]
        width = int(glen.max())  # HF trims all returned sequences to the longest
        limit, eos = self.dec.limit, self.dec.eos
        out = {}
        for k, j in enumerate(retry):
            row = seq[k, :limit].tolist()
            capped = width >= limit and eos not in row
            out[j] = [dict(text=texts[k], frames=lens_all[j], capped=capped)]
        return out


def load(model_dir, compile=True):
    f = Fast.__new__(Fast)
    f._dir = model_dir
    Fast.__init__(f, model_dir, compile=compile)
    return f
