"""Check native boundary placement against Transformers on randomly generated scores and ties."""
import ctypes as ct
import sys
import numpy as np
from transformers.models.cohere_asr_v2.processing_cohere_asr_v2 import _place_word_boundaries
place=ct.CDLL(sys.argv[1] if len(sys.argv)>1 else './place.so').place
place.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_double]
rng=np.random.default_rng(42)
for trial in range(1000):
    n=int(rng.integers(15,500))
    anchors=np.sort(rng.integers(0,n,2*int(rng.integers(1,20)),dtype=np.int32))
    out=np.empty_like(anchors)
    scores=rng.normal(size=(n,2)) if trial%2 else rng.integers(-3,4,size=(n,2)).astype(float)
    ref=_place_word_boundaries(scores[:,0],scores[:,1],anchors.reshape(-1,2).tolist(),window=48,penalty=0.05,min_duration=6)
    ok=place(n,len(anchors),scores.ctypes.data,anchors.ctypes.data,out.ctypes.data,48,6,0.05)
    assert (not ok and ref is None) or (ok and out.reshape(-1,2).tolist()==[list(z) for z in ref]),trial
print('1000 boundary tests passed')
