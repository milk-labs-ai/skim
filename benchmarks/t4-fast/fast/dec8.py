"""INT8 Skim decoder for sm_75 (same scheme as enc8).

The decoder residual stream is kept rotated by Q = blockdiag(H128): the token embeddings written into it are
rotated, the GEMMs that read it (self-attn qkv, cross-attn q, FFN in, LM head) take rot_in weights, and the GEMMs
that write it (self-attn out, cross-attn out, FFN out) take rot_out(rot_in(.)) weights with an online FWHT on their
inputs in the fused quantizers. Activations are int8 per token, weights int8 per output channel; residual adds
happen in the GEMM epilogue. The cross-attention memory (K/V of the encoder frames) is stored in int8 with one
scale per frame and head when SKIM_KV8=1 (default fp16). Self-attention, RoPE and the beam/greedy heads are unchanged.
"""
import os

import torch
import triton
import triton.language as tl

import i8
import kern
import skimfast as sf

HALF, DEV = sf.HALF, sf.DEV
KV8 = os.environ.get("SKIM_KV8", "0") == "1"  # cross-attention memory in int8 (per frame, head scales); off:
# measured +0.6% speed and +1 edit on the benchmark
FIXED = os.environ.get("SKIM_DEC_CFG")  # force one GEMM tile config (testing)


def pick(B, N):
    """GEMM tile config for B rows and N output columns (measured on T4, see gbench.py):
    4 = 32x32x64, 2 = 64x64x64, 0 = 128x128x64."""
    if FIXED is not None:
        return int(FIXED)
    if i8.SM80:
        return pick80(B, N)
    if B <= 32:
        return 4
    if B <= 64:
        return 2
    if B <= 128:
        return 0 if N >= 6144 else 2
    return 0 if N >= 2048 else 2


def pick80(B, N):
    """sm_80+ (L4, measured with gbench.py): 2 = 64x64x64, 4 = 32x32x64, 8 = 64x128x64, 10 = 64x64x128,
    0 = 128x128x64, 7 = 128x64x64, all multistage. N = 1024 also covers the K = 3072 down projection."""
    if B <= 32:
        return {2048: 10, 6144: 8}.get(N, 4 if N >= 16384 and B <= 16 else 8 if N >= 16384 else 10)
    if B <= 64:
        return {1024: 10, 2048: 2}.get(N, 8)
    if B <= 128:
        return 10 if N <= 1024 else 8
    return {1024: 8, 2048: 2, 6144: 0}.get(N, 7)


@triton.jit
def _qheads(kv_ptr, q_ptr, s_ptr, NHD: tl.constexpr, D: tl.constexpr):
    """Row r of kv [N, NHD * D] fp16 -> int8 with one absmax scale per D-wide head slice."""
    r = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, NHD)[:, None] * D + tl.arange(0, D)[None, :]
    x = tl.load(kv_ptr + r * NHD * D + i).to(tl.float32)
    sc = tl.maximum(tl.max(tl.abs(x), 1), 1e-8) / 127.0
    y = x / sc[:, None]
    y = tl.where(y >= 0, y + 0.5, y - 0.5)
    tl.store(q_ptr + r * NHD * D + i, y.to(tl.int8))
    tl.store(s_ptr + r * NHD + tl.arange(0, NHD), sc)


@triton.jit
def _attn_cross8(cq_ptr, cqn_ptr, kv_ptr, ks_ptr, off_ptr, len_ptr, o_ptr, s_t, k_off, v_off, ks_t, k_h, v_h,
                 eps, scale, NH: tl.constexpr, D: tl.constexpr, BS: tl.constexpr):
    """kern._attn_cross over int8 K/V with per (frame, head) scales: the K scale is applied to the scores and
    the V scale to the softmax weights."""
    b = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, D)
    x = tl.load(cq_ptr + b * NH * D + h * D + d).to(tl.float32)
    var = tl.sum(x * x, 0) / D
    q = (x * tl.rsqrt(var + eps)).to(tl.float16).to(tl.float32)
    q = (q * tl.load(cqn_ptr + d).to(tl.float32)).to(tl.float16).to(tl.float32) * scale
    off = tl.load(off_ptr + b)
    n = tl.load(len_ptr + b)
    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)
    for start in range(0, n, BS):
        t = start + tl.arange(0, BS)
        msk = t < n
        fr = (off + t).to(tl.int64)
        rows = fr * s_t
        k = tl.load(kv_ptr + rows[:, None] + k_off + h * D + d[None, :], mask=msk[:, None], other=0).to(tl.float32)
        ksc = tl.load(ks_ptr + fr * ks_t + k_h + h, mask=msk, other=0.0)
        sc = tl.sum(k * q[None, :], 1) * ksc
        sc = tl.where(msk, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new)
        v = tl.load(kv_ptr + rows[:, None] + v_off + h * D + d[None, :], mask=msk[:, None], other=0).to(tl.float32)
        vsc = tl.load(ks_ptr + fr * ks_t + v_h + h, mask=msk, other=0.0)
        l_i = l_i * alpha + tl.sum(p, 0)
        acc = acc * alpha + tl.sum((p * vsc)[:, None] * v, 0)
        m_i = m_new
    tl.store(o_ptr + b * NH * D + h * D + d, (acc / l_i).to(tl.float16))


class Decoder8(sf.Decoder):
    def __init__(self, model, prompt, **kw):
        orig = sf.h16
        sf.h16 = lambda t: None if t is None else t.to(DEV, torch.float32).contiguous()
        try:
            super().__init__(model, prompt, **kw)  # folded fp32 weights
        finally:
            sf.h16 = orig
        h = sf.h16
        z = lambda n: torch.zeros(n, device=DEV, dtype=HALF)
        for L in self.layers:
            L.q_qkv = (*i8.qweight(i8.rot_in(L.wqkv)), z(L.wqkv.shape[0]))
            L.q_o = (*i8.qweight(i8.rot_out(i8.rot_in(L.wo))), z(L.wo.shape[0]))
            L.q_cq = (*i8.qweight(i8.rot_in(L.wcq)), z(L.wcq.shape[0]))
            L.q_co = (*i8.qweight(i8.rot_out(i8.rot_in(L.wco))), z(L.wco.shape[0]))
            L.q_gu = (*i8.qweight(i8.rot_in(L.wgu)), z(L.wgu.shape[0]))
            L.q_d = (*i8.qweight(i8.rot_out(i8.rot_in(L.wd))), z(L.wd.shape[0]))
            L.qn, L.kn, L.cqn, L.ckn = h(L.qn), h(L.kn), h(L.cqn), h(L.ckn)
            for nm in ("wqkv", "wo", "wcq", "wco", "wgu", "wd"):
                delattr(L, nm)
        self.q_lm = (*i8.qweight(i8.rot_in(self.lm)), z(self.lm.shape[0]))
        self.emb = h(i8.rot_in(self.emb))  # embeddings enter the rotated residual stream
        self.lm = None
        self.wkvx = h(self.wkvx)
        R = self.max_rows
        e = lambda *s, dt: torch.zeros(*s, device=DEV, dtype=dt)
        self.hq, self.hs = e(R, self.dm, dt=torch.int8), e(R, dt=torch.float32)
        self.oq, self.os_ = e(R, self.nh * self.hd, dt=torch.int8), e(R, dt=torch.float32)
        self.aq, self.as_ = e(R, self.ff, dt=torch.int8), e(R, dt=torch.float32)
        if KV8:
            W = self.kv.shape[1]
            self.kvq = e(self.max_frames, W, dt=torch.int8)
            self.kvs = e(self.max_frames, W // self.hd, dt=torch.float32)
        torch.cuda.empty_cache()

    def set_cross(self, enc_packed, lens):
        offs = super().set_cross(enc_packed, lens)
        if KV8:
            W = self.kv.shape[1]
            _qheads[(enc_packed.shape[0],)](self.kv, self.kvq, self.kvs, NHD=W // self.hd, D=self.hd, num_warps=8)
        return offs

    def _cross(self, B, i, o):
        nh, hd = self.nh, self.hd
        if not KV8:
            return kern.attn_cross(self.cq[:B], self.layers[i].cqn, self.kv, i, self.off[:B], self.ln[:B], o,
                                   self.eps, hd ** -0.5, nh, hd)
        k_off = i * 2 * nh * hd
        _attn_cross8[(B, nh)](self.cq, self.layers[i].cqn, self.kvq, self.kvs, self.off, self.ln, o,
                              self.kvq.stride(0), k_off, k_off + nh * hd, self.kvs.stride(0), 2 * nh * i,
                              2 * nh * i + nh, self.eps, hd ** -0.5, NH=nh, D=hd, BS=32, num_warps=2)

    def _step(self, B, force, beam=False):
        eps, nh, nkv, hd = self.eps, self.nh, self.nkv, self.hd
        scale = hd ** -0.5
        c = {n: pick(B, n) for n in (self.dm, 2 * self.ff, (nh + 2 * nkv) * hd, self.V)}
        cq_, cd = c[self.dm], c[self.dm]
        x = self.x[:B]
        hq, hs, oq, os_ = self.hq[:B], self.hs[:B], self.oq[:B], self.os_[:B]
        o = self.o[:B]
        i8.rms_q(x, hq, hs, eps)
        for i, L in enumerate(self.layers):
            i8.gemm(hq, hs, *L.q_qkv, self.qkv[:B], cfg=c[(nh + 2 * nkv) * hd])
            kern.qkv_post(self.qkv[:B], L.qn, L.kn, self.cos, self.sin, self.pos, self.q[:B], self.kc[i][:B],
                          self.vc[i][:B], eps, nh, nkv, hd)
            kern.attn_self(self.q[:B], self.kc[i][:B], self.vc[i][:B], self.pos, o, nh, nkv, hd, scale)
            i8.quant(o, oq, os_, rot=True)
            i8.gemm(oq, os_, *L.q_o, x, residual=True, cfg=cd)
            i8.rms_q(x, hq, hs, eps)
            i8.gemm(hq, hs, *L.q_cq, self.cq[:B], cfg=cq_)
            self._cross(B, i, o)
            i8.quant(o, oq, os_, rot=True)
            i8.gemm(oq, os_, *L.q_co, x, residual=True, cfg=cd)
            i8.rms_q(x, hq, hs, eps)
            i8.gemm(hq, hs, *L.q_gu, self.gu[:B], cfg=c[2 * self.ff])
            i8.swiglu_q(self.gu[:B], self.aq[:B], self.as_[:B])
            i8.gemm(self.aq[:B], self.as_[:B], *L.q_d, x, residual=True, cfg=cd)
            i8.rms_q(x, hq, hs, eps)
        if force:
            kern.force_emb(self.prompt, self.pos, self.emb, x)
        elif beam:
            i8.gemm(hq, hs, *self.q_lm, self.z[:B], cfg=c[self.V])
            self._beam_head(B)
        else:
            i8.gemm(hq, hs, *self.q_lm, self.z[:B], cfg=c[self.V])
            kern.greedy_head(self.z[:B], self.act[:B], self.tot[:B], self.cnt[:B], self.toks[:B], self.pos, self.P,
                             self.emb, x, self.pad, self.eos)
        self.pos.add_(1)

    def _beam_head(self, B):
        """As sf.Decoder._beam_head, with the logits already in self.z (INT8 LM head in _step)."""
        K, V, Lg = self.K, self.V, self.limit + 1
        nb = B // K
        z = self.z[:B]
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
