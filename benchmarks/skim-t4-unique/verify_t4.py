from t4 import grouped, audio, run, load, pq, torch, time, words, errors, json
import hashlib
from pathlib import Path
from collections import Counter

torch.set_num_threads(4)
torch.set_grad_enabled(False)
print("DEVICE", torch.cuda.get_device_name(), torch.__version__)
assert "T4" in torch.cuda.get_device_name()
data = audio()
ids = sorted(sorted(range(1, len(data)), key=lambda i: len(data[i][1]))[:64])
m, p = load("skim", "skim")
refs = pq.read_table("speech.parquet", columns=["text"]).column(0).to_pylist()
ref = [words(refs[i]) for i in ids]
sec = sum(len(data[i][1]) for i in ids) / 16000
sync = torch.cuda.synchronize
clock = time.perf_counter


def queue(size, copies=4):
    q = ids * copies
    ix = sorted(range(len(q)), key=lambda j: len(data[q[j]][1]))
    for i in range(0, len(q), size):
        idx = ix[i : i + size]
        yield idx, [data[q[j]][1] for j in idx]


def whole(fn, size, copies):
    result = [None] * (len(ids) * copies)
    for idx, xs in queue(size, copies):
        for j, row in zip(idx, fn(m, p, xs), strict=True):
            result[j] = row
    return result


def hashout(out):
    return hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()


def check(out, copies):
    diffs = [
        [
            i
            for i, (a, b) in enumerate(zip(base * copies, out, strict=True))
            if a[k] != b[k]
        ]
        for k in range(3)
    ]
    edits = sum(errors(a, words(b[0])) for a, b in zip(ref * copies, out))
    return [len(d) for d in diffs], edits


def bench(label, fn=grouped, size=64, copies=4, rounds=1):
    for r in range(rounds + 1):
        sync()
        torch.cuda.reset_peak_memory_stats()
        start = clock()
        out = whole(fn, size, copies)
        sync()
        t = clock() - start
        diff, edits = check(out, copies)
        print(
            "BENCH",
            label,
            size,
            copies,
            r,
            round(t, 6),
            round(sec * copies / t, 3),
            diff,
            edits,
            torch.cuda.max_memory_allocated(),
            hashout(out),
        )
        if any(diff):
            for i, (a, b) in enumerate(zip(base * copies, out)):
                if a != b:
                    print("MISMATCH", i, ids[i % 64], a[:2], b[:2])
                    break
            break


def testpipe(label, fn, size, copies=4, rounds=2):
    for r in range(rounds + 1):
        sync()
        torch.cuda.reset_peak_memory_stats()
        start = clock()
        out = fn(m, p, [data[i][1] for i in ids * copies], size)
        sync()
        t = clock() - start
        diff, edits = check(out, copies)
        print(
            "BENCH",
            label,
            size,
            copies,
            r,
            round(t, 6),
            round(sec * copies / t, 3),
            diff,
            edits,
            torch.cuda.max_memory_allocated(),
            hashout(out),
        )
        if any(diff):
            break


with torch.inference_mode():
    import skim_fast

    print("SHA", hashlib.sha256(Path("skim_fast.py").read_bytes()).hexdigest())
    base = [run("skim", m, p, [data[i][1]])[0] for i in ids]
    print(
        "BASE",
        sec,
        check(base, 1),
        sum(map(len, ref)),
        hashout(base),
        Counter(o[1] for o in base),
    )
    bench("previous")
    testpipe("package", skim_fast.pipeline, 64, 4, 6)
    testpipe("shortqueue", skim_fast.pipeline, 64, 1, 4)
