import json, time, traceback, hashlib, sys, gc
import numpy as np
import pyarrow.parquet as pq
from adapter import load, run, torch
from corpus import load as read_audio
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

norm = EnglishTextNormalizer({})


def words(s):
    return norm(s).split()


def errors(ref, hyp):
    p = list(range(len(hyp) + 1))
    for i, x in enumerate(ref, 1):
        q = [i]
        for j, y in enumerate(hyp, 1):
            q.append(min(q[-1] + 1, p[j] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]


def digest(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()[:20]


@torch.inference_mode()
def main(name):
    torch.set_num_threads(4)
    print("DEVICE", name, torch.cuda.get_device_name(), torch.__version__)
    assert "T4" in torch.cuda.get_device_name()
    data = read_audio()
    refs = pq.read_table("speech.parquet", columns=["text"]).column(0).to_pylist()
    ids = sorted(range(1, 65), key=lambda i: len(data[i][1]))
    seconds = sum(len(data[i][1]) for i in ids) / 16000
    count = sum(len(words(refs[i])) for i in ids)
    print("SET", name, seconds, count, ids)
    m, p = load(name, name)

    def infer(xs, reuse):
        return run(name, m, p, xs, reuse=reuse)

    def trial(b, reuse):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        infer([data[i][1] for i in ids[:b]], reuse)
        batches = [[data[i][1] for i in ids[j : j + b]] for j in range(0, len(ids), b)]
        torch.cuda.synchronize()
        start = time.perf_counter()
        results = [item for xs in batches for item in infer(xs, reuse)]
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        assert len(results) == len(ids)
        e = sum(errors(words(refs[i]), words(t)) for i, (t, r, w) in zip(ids, results))
        for t, r, w in results:
            assert t.strip() and all(
                0 <= a <= b for a, b in [o["timestamp"] for o in w]
            )
        tup = [(digest(t), r, digest(w)) for t, r, w in results]
        print(
            "MEASURE",
            name,
            b,
            int(reuse),
            elapsed,
            seconds / elapsed,
            torch.cuda.max_memory_allocated(),
            e,
            count,
            100 * e / count,
            sum(r != "greedy" for _, r, _ in results),
        )
        return tup

    base = None
    for b in [1, 2, 4, 8, 16, 32]:
        outputs = {}
        for reuse in [False, True] if b in [1, 4, 16] else [True, False]:
            try:
                res = trial(b, reuse)
                outputs[reuse] = res
                if base is None:
                    base = res
                    for i, row in zip(ids, res):
                        print("BASE", name, i, *row)
                print(
                    "COMPARE",
                    name,
                    b,
                    int(reuse),
                    *[sum(a[j] != c[j] for a, c in zip(base, res)) for j in range(3)],
                )
                for i, a, c in zip(ids, base, res):
                    if a[0] != c[0]:
                        print("CHANGE", name, b, int(reuse), i, c[0])
            except Exception:
                traceback.print_exc()
            gc.collect()
        if len(outputs) == 2:
            print(
                "PAIR",
                name,
                b,
                *[
                    sum(a[j] != c[j] for a, c in zip(outputs[False], outputs[True]))
                    for j in range(3)
                ],
            )
    x = data[0][1]
    noisy = x + np.random.default_rng(732).normal(0, x.std() * 2, len(x)).astype(
        "float32"
    )
    a = infer([noisy], False)
    c = infer([noisy], True)
    print("NOISE", name, a[0][1], a == c, len(a[0][2]))
    print("DONE", name)


if __name__ == "__main__":
    main(sys.argv[1])
