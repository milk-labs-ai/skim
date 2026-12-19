"""Skim fast T4 path, current version: skim7 pipeline with the INT8 decoder (dec8.Decoder8).

    import skim8
    model = skim8.load("/path/to/skim-0.5_cohere-transcribe-2.0-nano")
    rows = model.transcribe(wavs, timestamps=True)  # [(text, route, words)] in input order

Takes 16 kHz mono float32 clips of 0.1-11 s (the range the benchmark and the WER checks cover); longer queues are
run 256 clips at a time. The subsampler front runs the Triton kernel; SKIM_SUBK=1 switches to cu/sub.cu, about 4%
faster but 16 more edits than 0.5.4 over full LibriSpeech test-clean + test-other (1,935 vs 1,919).
"""
import os

os.environ.setdefault("SKIM_SUBK", "0")

import dec8
import skim7
import skimfast as sf

sf.Decoder = dec8.Decoder8
TIMES = sf.TIMES
MAX_CLIPS, MIN_SAMPLES, MAX_SAMPLES = 256, 1600, 176000


class Fast8(skim7.Fast7):
    def transcribe(self, wavs, timestamps=True, **kw):
        for i, x in enumerate(wavs):
            if not MIN_SAMPLES <= len(x) <= MAX_SAMPLES:
                raise ValueError(f"the fast T4 path takes 16 kHz clips of 0.1-11 s; clip {i} has {len(x)} samples")
        out = []
        for s in range(0, len(wavs), MAX_CLIPS):
            out += list(super().transcribe(wavs[s:s + MAX_CLIPS], timestamps=timestamps, **kw))
        return out


def load(model_dir, compile=True):
    return Fast8(model_dir, compile=compile)
