"""Check the committed verification logs against Skim 0.5.3 with stdlib only."""

import csv
import hashlib
import statistics
from pathlib import Path

base = Path(__file__).resolve().parent
old = base.parent / "skim-053"
manifest = (base / "manifest.csv").read_bytes()
assert manifest == (old / "manifest.csv").read_bytes()
sha = hashlib.sha256(manifest).hexdigest()
assert sha == "47a0e4721450e7c191a4f555d69065cd373fbcc6da432533585a415aeb6ed334"
rows = list(csv.DictReader(manifest.decode().splitlines()))
assert len(rows) == len({r["pcm_sha256"] for r in rows}) == 256
sec = sum(int(r["samples"]) for r in rows) / 16000
cpu = {
    l.split()[0]: l.split()[-1] for l in (old / "validate.log").read_text().splitlines()
}
with (old / "t4_pairs.csv").open() as f:
    t4 = list(csv.DictReader(f))
for device, n, edits in [("cpu", 1, 69), ("t4", 6, 68)]:
    lines = (base / (device + ".log")).read_text().splitlines()
    assert lines[-1] == f"PASS {device} 256"
    assert f"MANIFEST {sha} {sec}" in lines
    assert "0.5.4" in lines[0]
    passes = [s.split() for s in lines if s.startswith("PASS_DATA ")]
    assert len(passes) == 2 * n
    for mode in ("True", "False"):
        expected = (
            {cpu["queue" if mode == "True" else "text"]}
            if device == "cpu"
            else {r["output_hash"] for r in t4 if r["timestamps"] == mode}
        )
        selected = [r for r in passes if r[2] == mode]
        assert [int(r[1]) for r in selected] == list(range(n))
        assert len(expected) == 1 and {r[-1] for r in selected} == expected
        assert all(
            int(r[5]) == edits
            and r[6] == "3800"
            and abs(sec / float(r[3]) - float(r[4])) < 1e-6
            for r in selected
        )
        print(
            device,
            mode,
            round(sec / statistics.median(float(r[3]) for r in selected), 2),
            edits,
        )
