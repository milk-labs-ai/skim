import io, hashlib, json, pathlib, numpy as np, requests, soundfile as sf, pyarrow.parquet as pq

url = "https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/resolve/5be91486e11a2d616f4ec5db8d3fd248585ac07a/clean/validation-00000-of-00001.parquet"


def load():
    path = pathlib.Path("speech.parquet")
    if not path.exists():
        r = requests.get(url)
        r.raise_for_status()
        path.write_bytes(r.content)
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "4e69a06fa5edc90921e5e7e39a7084881f8b3ed9c805c574f4f39c6fde27c603"
    )
    rows = pq.read_table(path, columns=["audio", "id"]).to_pylist()

    def read(row):
        x, s = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        assert s == 16000
        return x

    return [(r["id"], read(r)) for r in rows]
