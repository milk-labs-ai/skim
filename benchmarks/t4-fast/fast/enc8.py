"""INT8 Skim encoder for sm_75.

The residual stream is kept rotated by Q = blockdiag(H128) (folded into every weight that reads or writes it),
so the inputs of the FFN-in, QKV and conv-in GEMMs are rotated for free. The inputs of the FFN-out, attention-out
and conv-out GEMMs are rotated online by the fused quantizers (cu/qk.cu). Activations are int8 per token, weights
int8 per output channel; dequant, bias and the residual add happen in the GEMM epilogue (cu/i8gemm.cu).
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

import i8
import kern_enc
import skimfast as sf

HALF, DEV = sf.HALF, sf.DEV
VARLEN = os.environ.get("SKIM_VARLEN", "1") == "1"  # packed variable-length attention (no per-bucket padding)


class MetaV(sf.Meta):
    def __init__(self, el, buckets, H, D):
        super().__init__(el, buckets, H, D)
        el = np.asarray(el, np.int64)
        self.cu = torch.from_numpy(np.concatenate([[0], np.cumsum(el)]).astype(np.int32)).to(DEV)
        self.maxlen = int(el.max())
        N = int(el.sum())
        self.base_p = torch.arange(N, device=DEV, dtype=torch.int64) * (H * D)
        self.hs_p = torch.full((N,), D, device=DEV, dtype=torch.int32)


sf.Meta = MetaV


class Encoder8(sf.Encoder):
    def __init__(self, enc, cfg, compile=True):
        orig = sf.h16
        sf.h16 = lambda t: None if t is None else t.to(DEV, torch.float32).contiguous()
        try:
            super().__init__(enc, cfg, compile)  # folded fp32 weights
        finally:
            sf.h16 = orig
        h = sf.h16
        for nm in ("s_w0", "s_b0", "s_w1", "s_b1", "s_w2", "s_b2", "s_w3", "s_b3", "s_w4", "s_b4"):
            setattr(self, nm, h(getattr(self, nm)))
        C = self.sub_w.shape[0]
        self.sub_w, self.sub_b = h(i8.rot_out(self.sub_w)), h(i8.rot_out(self.sub_b))
        Qf = i8.rot_in(torch.eye(C, device=DEV, dtype=torch.float32))
        self.Qf = h(Qf)
        self.Mo = h(Qf * self.out_w[None, :])
        z = lambda n: torch.zeros(n, device=DEV, dtype=HALF)
        for L in self.layers:
            for tag in ("f1", "f2"):
                w = getattr(L, tag + "_wgu")
                b = getattr(L, tag + "_bgu")
                q, s = i8.qweight(i8.rot_in(w))
                setattr(L, tag + "_qgu", (q, s, h(b) if b is not None else z(w.shape[0])))
                w = getattr(L, tag + "_wd")
                b = getattr(L, tag + "_bd")
                q, s = i8.qweight(i8.rot_out(i8.rot_in(w)))
                setattr(L, tag + "_qd", (q, s, h(i8.rot_out(b)) if b is not None else z(w.shape[0])))
                for nm in ("_wgu", "_bgu", "_wd", "_bd"):
                    delattr(L, tag + nm)
            q, s = i8.qweight(i8.rot_in(L.wqkv))
            L.qqkv = (q, s, z(L.wqkv.shape[0]))
            q, s = i8.qweight(i8.rot_out(i8.rot_in(L.wo)))
            L.qo = (q, s, h(i8.rot_out(L.bo)) if L.bo is not None else z(L.wo.shape[0]))
            q, s = i8.qweight(i8.rot_in(L.wp1))
            L.qp1 = (q, s, h(L.bp1) if L.bp1 is not None else z(L.wp1.shape[0]))
            q, s = i8.qweight(i8.rot_out(i8.rot_in(L.wp2)))
            L.qp2 = (q, s, h(i8.rot_out(L.bp2)) if L.bp2 is not None else z(L.wp2.shape[0]))
            L.qn, L.kn, L.wdw, L.bdw = h(L.qn), h(L.kn), h(L.wdw), h(L.bdw)
            for nm in ("wqkv", "wo", "bo", "wp1", "bp1", "wp2", "bp2"):
                delattr(L, nm)
        self.out_w = h(self.out_w)
        torch.cuda.empty_cache()

    def __call__(self, x, meta, keep=(9, 19)):
        """x [N, C] packed subsampler outputs (rotated basis). Returns final [N, C] and kept hidden states."""
        N, C = x.shape
        H, D, eps = self.heads, self.hd, self.eps
        e = lambda *s, dt=HALF: torch.empty(*s, device=DEV, dtype=dt)
        hq, hs = e(N, C, dt=torch.int8), e(N, dt=torch.float32)
        L0 = self.layers[0]
        F2 = L0.f1_qd[0].shape[1]
        aq, as_ = e(N, F2, dt=torch.int8), e(N, dt=torch.float32)
        gu, qkv, p = e(N, 2 * F2), e(N, L0.qqkv[0].shape[0]), e(N, L0.qp1[0].shape[0])
        if VARLEN:
            qf, kf, vf = e(N, H, D), e(N, H, D), e(N, H, D)
        else:
            qf = torch.zeros(meta.flat, device=DEV, dtype=HALF)
            kf, vf = torch.zeros_like(qf), torch.zeros_like(qf)
        kept = {}
        i8.rms_q(x, hq, hs, eps)
        for i, L in enumerate(self.layers):
            for tag in ("f1", "f2"):
                if tag == "f2":
                    i8.gemm(hq, hs, *L.qp1, p)
                    i8.glu_dw_q(p, L.wdw, L.bdw, meta.pos, meta.slen, hq, hs)
                    i8.gemm(hq, hs, *L.qp2, x, residual=True)
                    i8.rms_q(x, hq, hs, eps)
                i8.gemm(hq, hs, *getattr(L, tag + "_qgu"), gu)
                i8.swiglu_q(gu, aq, as_)
                i8.gemm(aq, as_, *getattr(L, tag + "_qd"), x, residual=True)
                i8.rms_q(x, hq, hs, eps)
                if tag == "f1":
                    i8.gemm(hq, hs, *L.qqkv, qkv)
                    if VARLEN:
                        i8.qkv_rope(qkv, L.qn, L.kn, self.cos, self.sin, meta.pos, meta.base_p, meta.hs_p, qf, kf, vf,
                                    eps)
                        o = torch.ops.aten._efficient_attention_forward(
                            qf[None], kf[None], vf[None], None, meta.cu, meta.cu, meta.maxlen, meta.maxlen, 0.0, 0,
                            False, scale=D ** -0.5)[0]
                        i8.quant(o.view(N, H * D), hq, hs, rot=True)
                    else:
                        i8.qkv_rope(qkv, L.qn, L.kn, self.cos, self.sin, meta.pos, meta.base, meta.hs, qf, kf, vf, eps)
                    for r0, r1, off, nb, Tb, km in ([] if VARLEN else meta.buckets):
                        sl = slice(off, off + nb * H * Tb * D)
                        ob = F.scaled_dot_product_attention(qf[sl].view(nb, H, Tb, D), kf[sl].view(nb, H, Tb, D),
                                                            vf[sl].view(nb, H, Tb, D), attn_mask=km)
                        i8.heads_q(ob, meta.bidx[r0:r1], meta.pos[r0:r1], hq[r0:r1], hs[r0:r1])
                    i8.gemm(hq, hs, *L.qo, x, residual=True)
                    i8.rms_q(x, hq, hs, eps)
            if i + 1 in keep:
                kept[i + 1] = torch.mm(x, self.Qf)
        hf = torch.empty_like(x)
        i8.rms_q(x, hq, hs, eps, hout=hf)
        return torch.mm(hf, self.Mo), kept
