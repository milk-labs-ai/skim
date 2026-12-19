"""ctypes wrapper for the fused subsampler front (cu/sub.cu)."""
import ctypes as ct
import os

import torch

import i8

_s = i8._build("sub")
_s.sub_conv01.argtypes = [ct.c_int] + [ct.c_void_p] * 8 + [ct.c_int] * 5 + [ct.c_void_p]
VARIANT = int(os.environ.get("SKIM_SUBV", "1"))


def sub_conv01(x, w0, b0, w1, b1, len2, len4, T2, T4, variant=None):
    """Same contract as kern_enc.sub_conv01: x [B, T0, 128] fp16 -> [B, T4, 32, C] fp16."""
    B, T0, F0 = x.shape
    C = w0.shape[0]
    assert F0 == 128 and x.is_contiguous() and len2.dtype == torch.int32 and len4.dtype == torch.int32
    out = torch.empty(B, T4, F0 // 4, C, device=x.device, dtype=torch.float16)
    v = VARIANT if variant is None else variant
    i8._chk(_s.sub_conv01(v, x.data_ptr(), w0.data_ptr(), b0.data_ptr(), w1.data_ptr(), b1.data_ptr(),
                          len2.data_ptr(), len4.data_ptr(), out.data_ptr(), B, T0, T2, T4, C, i8._st()), "sub_conv01")
    return out
