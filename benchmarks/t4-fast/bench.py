"""Benchmark harness: python bench.py IMPL [passes] [--profile]. IMPL is old (SkimBatch) or a module under fast/."""
import os, sys, time, json, hashlib, statistics
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fast"))
MODEL = os.environ.get("SKIM_MODEL", "/tmp/w/model")  # local copy of milk-labs/skim-0.5_cohere-transcribe-2.0-nano
BENCH = os.environ.get("SKIM_BENCH", os.path.join(HERE, "..", "skim-054"))
REF = os.environ.get("SKIM_REF", os.path.join(HERE, "ref_old.json"))  # written by `python bench.py old`
sys.path.insert(0, BENCH)
import torch
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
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

def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()

def load_data():
    cwd = os.getcwd(); os.chdir(BENCH)
    from unique import queue
    d = queue(); os.chdir(cwd)
    return d

def load_old():
    """0.5.4 SkimBatch("t4") as shipped. On a GPU other than a T4 (L4, A10G, ...) its sm_75 check is bypassed for
    construction only, so the unmodified 0.5.4 T4 pipeline is measured as the baseline on that GPU."""
    from milk_asr import SkimBatch
    cap = torch.cuda.get_device_capability
    if cap() != (7, 5):
        torch.cuda.get_device_capability = lambda *a: (7, 5)
    try:
        return SkimBatch("t4", model_id=MODEL, local_files_only=True)
    finally:
        torch.cuda.get_device_capability = cap

def compare(rows, ref):
    tdiff = sum(a[0] != b[0] for a, b in zip(rows, ref))
    rdiff = sum(a[1] != b[1] for a, b in zip(rows, ref))
    ds = []
    for a, b in zip(rows, ref):
        if a[0] == b[0] and a[2] and b[2] and len(a[2]) == len(b[2]):
            for wa, wb in zip(a[2], b[2]):
                ds.append(abs(wa["timestamp"][0] - wb["timestamp"][0]))
                ds.append(abs(wa["timestamp"][1] - wb["timestamp"][1]))
    exact = sum(d == 0 for d in ds)
    return tdiff, rdiff, (sum(ds) / max(len(ds), 1)), (max(ds) if ds else 0), exact, len(ds)

def main():
    impl = sys.argv[1]
    passes = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 6
    profile = "--profile" in sys.argv
    modes = [True, False]
    if "--ts-only" in sys.argv: modes = [True]
    data = load_data()
    xs = [x for _, x, _ in data]
    sec = sum(map(len, xs)) / 16000
    t0 = time.perf_counter()
    if impl == "old":
        model = load_old()
    else:
        mod = __import__(impl)
        model = mod.load(MODEL)
    print("LOAD", time.perf_counter() - t0, flush=True)
    for mode in modes:
        t0 = time.perf_counter()
        model.transcribe(xs, timestamps=mode)
        torch.cuda.synchronize()
        print("WARM", mode, time.perf_counter() - t0, flush=True)
    ref = None
    if os.path.exists(REF):
        ref = json.load(open(REF))
    if profile:
        from torch.profiler import profile as prof, ProfilerActivity
        with prof(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            model.transcribe(xs, timestamps=True)
            torch.cuda.synchronize()
        print(p.key_averages().table(sort_by="cuda_time_total", row_limit=40))
        print(p.key_averages().table(sort_by="cpu_time_total", row_limit=40))
        return
    times = {m: [] for m in modes}
    for i in range(passes):
        for mode in (modes if i % 2 == 0 else modes[::-1]):
            torch.cuda.synchronize()
            start = time.perf_counter()
            rows = model.transcribe(xs, timestamps=mode)
            torch.cuda.synchronize()
            el = time.perf_counter() - start
            times[mode].append(el)
            rows = [(t, r, [dict(text=w["text"], timestamp=list(w["timestamp"])) for w in ws]) for t, r, ws in rows]
            edits, n = map(sum, zip(*[errors(t, r[0]) for (_, _, t), r in zip(data, rows)]))
            routes = {}
            for r in rows: routes[r[1]] = routes.get(r[1], 0) + 1
            line = f"PASS {i} ts={mode} {el:.4f}s {sec/el:.1f}x edits={edits}/{n} hash={digest(rows)[:12]} routes={routes}"
            if ref is not None and mode:
                line += " vs_old(textdiff,routediff,mean_ts_dev,max_ts_dev,exact,n)=" + str(compare(rows, ref))
            print(line, flush=True)
            if impl == "old" and mode and ref is None:
                json.dump(rows, open(REF, "w"))
                ref = rows
    for mode, ts in times.items():
        med = statistics.median(ts)
        print(f"RESULT ts={mode} median {med:.4f}s {sec/med:.1f}x  min {min(ts):.4f}s {sec/min(ts):.1f}x", flush=True)

if __name__ == "__main__":
    main()
