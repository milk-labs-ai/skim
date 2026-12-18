"""Check the measured minimum, exact output counts and file digest."""

import sys, hashlib, json, statistics, csv, re
from pathlib import Path

lines = (
    Path(sys.argv[1] if len(sys.argv) > 1 else "t4_400.log").read_text().splitlines()
)
assert "SHA " + hashlib.sha256(Path("skim_fast.py").read_bytes()).hexdigest() in lines
base = next(x for x in lines if x.startswith("BASE ")).split()
duration = float(base[1])
assert duration == 349.479875
gold = base[7]
print("reference", gold)
records = []
for line in lines:
    if not line.startswith("BENCH "):
        continue
    label, size, copies, run, t, speed, ds, errors, mem, key = re.fullmatch(
        r"BENCH (\w+) (\d+) (\d+) (\d+) ([\d.]+) ([\d.]+) (\[.*\]) (\d+) (\d+) (\w+)",
        line,
    ).groups()
    c = int(copies)
    assert abs(duration * c / float(t) - float(speed)) < 0.002
    assert json.loads(ds) == [0, 0, 0] and int(errors) == 26 * c
    records.append(
        [
            label,
            int(size),
            64 * c,
            int(run),
            float(t),
            float(speed),
            *json.loads(ds),
            int(errors),
            843 * c,
            int(mem),
            key,
        ]
    )
with open("timings.csv", "w", newline="") as out:
    w = csv.writer(out)
    w.writerow(
        "method batch requests repeat_zero_is_warmup elapsed_s rtfx text_diff route_diff word_diff edits words peak_bytes output_sha256".split()
    )
    w.writerows(records)
for label, n in [("previous", 1), ("package", 6), ("shortqueue", 4)]:
    selected = [r for r in records if r[0] == label and r[3]]
    assert len(selected) == n
    if label == "previous":
        old = selected[0][-1]
    assert all(r[-1] == (gold if label == "shortqueue" else old) for r in selected)
    secs = [r[4] for r in selected]
    total = duration * selected[0][2] / 64
    print(
        label,
        statistics.median(secs),
        total / statistics.median(secs),
        total / max(secs),
        total / min(secs),
    )
    if label == "package":
        assert total / max(secs) >= 400
