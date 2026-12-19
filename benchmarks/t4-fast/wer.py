"""WER on full LibriSpeech test splits (clips 0.1-11 s, the benchmark's range): python wer.py IMPL SPLIT [ts].

SPLIT is test-clean or test-other; reads LS/SPLIT.parquet (openslr/librispeech_asr @71cacbf, clean|other/test/0000.parquet).
"""
import io, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fast"))
MODEL = os.environ.get("SKIM_MODEL", "/tmp/w/model")  # local copy of milk-labs/skim-0.5_cohere-transcribe-2.0-nano
LS = os.environ.get("SKIM_LS", os.path.join(HERE, "ls"))
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
torch.set_num_threads(4)
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

norm = EnglishTextNormalizer({})


def errors(ref, hyp):
    a, b = norm(ref).split(), norm(hyp).split()
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1):
            q.append(min(q[-1] + 1, p[j] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1], len(a)


impl, split = sys.argv[1], sys.argv[2]
ts = len(sys.argv) > 3 and sys.argv[3] == "ts"
t = pq.read_table(f"{LS}/{split}.parquet", columns=["id", "audio", "text"])
ids, texts = t["id"].to_pylist(), t["text"].to_pylist()
xs, keep = [], []
for i in range(len(ids)):
    x, sr = sf.read(io.BytesIO(t["audio"][i].as_py()["bytes"]), dtype="float32")
    if 1600 <= len(x) <= 176000:
        xs.append(x); keep.append(i)
print("CLIPS", len(keep), "of", len(ids), "audio_s", sum(map(len, xs)) / 16000, flush=True)
if impl == "old":
    from milk_asr import SkimBatch
    model = SkimBatch("t4", model_id=MODEL, local_files_only=True)
else:
    model = __import__(impl).load(MODEL)
model.transcribe(xs[:256], timestamps=ts)
out, E, N, el = [], 0, 0, 0.0
for c in range(0, len(xs), 256):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    rows = model.transcribe(xs[c:c + 256], timestamps=ts)
    torch.cuda.synchronize(); el += time.perf_counter() - t0
    for k, r in enumerate(rows):
        i = keep[c + k]
        e, n = errors(texts[i], r[0])
        E += e; N += n
        out.append(dict(id=ids[i], hyp=r[0], route=r[1], edits=e, words=n))
json.dump(out, open(os.path.join(LS, f"wer_{impl}_{split}_{'ts' if ts else 'txt'}.json"), "w"))
print(f"WER {impl} {split} ts={ts} edits={E}/{N} = {100 * E / N:.3f}%  time {el:.1f}s "
      f"{sum(map(len, xs)) / 16000 / el:.1f}x", flush=True)
