"""Offline audit of the validation logs and clip-level comparisons."""

from pathlib import Path
import csv, hashlib, math


def read(name):
    with open(name, newline="") as f:
        return list(csv.DictReader(f))


assert (
    hashlib.sha256(Path("manifest.csv").read_bytes()).hexdigest()
    == "47a0e4721450e7c191a4f555d69065cd373fbcc6da432533585a415aeb6ed334"
)
manifest = read("manifest.csv")
rows = read("regression.csv")
assert len(rows) == 256 and [r["id"] for r in rows] == [r["id"] for r in manifest]
sec = sum(int(r["samples"]) for r in manifest) / 16000
assert all(
    r[k] == "True"
    for k in ["text_match", "route_match", "chunks_match", "text_only_match"]
    for r in rows
)
assert [sum(int(r[k]) for r in rows) for k in ["edits", "words"]] == [69, 3800]
results = {}
for file in ["validate.log", "wider.log"]:
    lines = Path(file).read_text().splitlines()
    assert lines[-1] == "PASS"
    for line in lines:
        if line.split()[0] in {"queue", "previous", "text", "two_by_eight"}:
            key, elapsed, rate, edits, sha = line.split()
            assert int(edits) == 69 and math.isclose(sec / float(elapsed), float(rate))
            assert sha == (
                "37d25041af5b7fbfc352b940a416eeaae67f54cc572e5c50d3c1f9b96a2165ae"
                if key == "text"
                else "839b6c90b60a495b2a9f2518544b7057a2764e555e54a3b40416c74e6a9d90c4"
            )
            results[key] = float(elapsed)
assert len(results) == 4
with open("queue_results.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["mode", "seconds", "rtfx", "wer_pct", "output_sha256_match"])
    for k, v in results.items():
        print(
            k,
            round(v, 3),
            round(sec / v, 3),
            round(100 * (results["previous"] / v - 1), 2),
        )
        w.writerow([k, v, sec / v, 6900 / 3800, True])
