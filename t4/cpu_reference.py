"""Optional CPU cross-check on exactly the same audio, outside GPU timings."""

from pathlib import Path
import sys
import json
import torch
from evaluate import digest, errors, words
from corpus import load
import pyarrow.parquet as pq


def cpu_decoder(name):
    if name == "skim":
        from milk_asr import Skim

        engine = Skim(device="cpu", model_id="skim", local_files_only=True)

        def decode(x):
            result = engine.transcribe(x)
            return result.text, result.words
    elif name == "one":
        sys.path.append(str(Path("one").resolve()))
        import recognize
        import mbr_cpu

        model, proc = recognize.load(
            "one/model.safetensors", "one/processor", device="cpu", verify=True
        )
        model = recognize.cache_weights(model)

        def decode(x):
            rows, _, _ = mbr_cpu.decode(model, proc, [x])
            return rows[0][0]["original"], []
    else:
        raise ValueError(name)
    return decode


def score(name, items):
    refs = pq.read_table("speech.parquet", columns=["text"]).column(0).to_pylist()
    count = mistakes = 0
    for i, t, w in items:
        ref = words(refs[i])
        count += len(ref)
        mistakes += errors(ref, words(t))
        print("CPU", name, i, digest(t), digest(w) if w else "-")
    print("WER", name, mistakes, count, 100 * mistakes / count)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    name = sys.argv[1]
    data = load()
    decode = cpu_decoder(name)
    score(name, ((i, *decode(data[i][1])) for i in range(1, 65)))
