"""Audit six timed passes, hashes, aggregate WER and per-clip equality without GPU dependencies."""
import csv
import hashlib
import math
import statistics
from pathlib import Path


def read(name):
    with open(name, newline="") as f:
        return list(csv.DictReader(f))


def audit():
    for name, sha in [
        ("manifest.csv", "47a0e4721450e7c191a4f555d69065cd373fbcc6da432533585a415aeb6ed334"),
        ("skim_fast.py", "055796274724567e431011882b65814e75f8a03e853122356ce2c64b8387c01f"),
    ]:
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == sha
    manifest = read("manifest.csv")
    clips = read("clips.csv")
    runs = read("passes.csv")
    assert len(manifest) == len(clips) == 256
    assert len(set(r["pcm_sha256"] for r in manifest)) == 256
    assert len(set(r["id"] for r in manifest)) == 256
    assert [r["id"] for r in clips] == [r["id"] for r in manifest]
    assert [int(r["pass"]) for r in runs] == list(range(7))
    secs = sum(int(r["samples"]) for r in manifest) / 16000
    words, base, edits = [sum(int(r[k]) for r in clips) for k in ("words","base_edits","edits")]
    text = sum(r["text_equal"]=="False" for r in clips)
    route = sum(r["route"]!=r["base_route"] for r in clips)
    timing = sum(r["words_equal"]=="False" for r in clips)
    for r in clips:
        same = r["text_equal"] == r["words_equal"] == "True" and r["base_route"]==r["route"]
        assert same == (r["base_hash"]==r["candidate_hash"])
    for r in runs:
        assert math.isclose(float(r["rtfx"])*float(r["elapsed_s"]),secs)
        assert [int(r[k]) for k in ("words","baseline_edits","edits","text_diff","route_diff","word_diff")] == [words,base,edits,text,route,timing]
    stable = len({r["digest"] for r in runs}) == 1
    elapsed = [float(r["elapsed_s"]) for r in runs[1:]]
    print("Audio seconds",secs,"Speakers",len(set(r["speaker"] for r in manifest)))
    print("Reference words",words,"Edits",base,edits,"WER %",100*base/words,100*edits/words)
    print("Differing clips (text, route, ordered words)",text,route,timing,"Stable",stable)
    print("Median, minimum, maximum throughput",secs/statistics.median(elapsed),secs/max(elapsed),secs/min(elapsed))
    passed = stable and base==edits and not (text or timing or route) and secs/max(elapsed)>=400
    print("PASS" if passed else "FAIL")
    return passed


if __name__ == "__main__":
    raise SystemExit(0 if audit() else 1)
