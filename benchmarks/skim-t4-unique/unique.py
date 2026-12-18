"""Freeze a deterministic, output-independent queue and verify every decoded waveform."""
import csv, hashlib, io, sys
from pathlib import Path
import pyarrow.parquet as pq
import requests
import soundfile as sf

URL = "https://huggingface.co/datasets/openslr/librispeech_asr/resolve/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean/test/0000.parquet"
SHA = "7113aa4c3cf963fb54697145719a7725f984c8836d1c494a554cbb9f1a017df0"

def digest(x):
    return hashlib.sha256(x).hexdigest()

def queue(path="test-clean.parquet", freeze=False):
    path = Path(path)
    if not path.exists():
        with requests.get(URL, stream=True, timeout=120) as response:
            response.raise_for_status()
            with path.open("wb") as target:
                for block in response.iter_content(1 << 20):
                    target.write(block)
    with path.open("rb") as src:
        assert hashlib.file_digest(src,"sha256").hexdigest() == SHA
    rows=pq.read_table(path,columns=["id","speaker_id","audio","text"])
    ids=rows["id"].to_pylist()
    seen=set()
    samples=[]
    manifest=io.StringIO()
    w=csv.writer(manifest,lineterminator="\n")
    w.writerow(["row","id","speaker","samples","pcm_sha256"])
    for i in sorted(range(len(ids)),key=lambda i:digest(ids[i].encode())):
        x,sr=sf.read(io.BytesIO(rows["audio"][i].as_py()["bytes"]),dtype="float32")
        assert sr==16000 and x.ndim==1
        if not 1600<=len(x)<=176000:continue
        sha=digest(x.astype("<f4").tobytes())
        if sha in seen:continue
        seen.add(sha)
        samples.append((ids[i],x,rows["text"][i].as_py()))
        w.writerow([i,ids[i],rows["speaker_id"][i].as_py(),len(x),sha])
        if len(samples)==256:break
    assert len(seen)==len(set(r[0] for r in samples))==256
    data=manifest.getvalue().encode()
    if freeze:Path("manifest.csv").write_bytes(data)
    assert Path("manifest.csv").read_bytes()==data
    print("MANIFEST",digest(data),sum(len(x) for _,x,_ in samples)/16000,flush=True)
    return samples

if __name__=="__main__":
    queue(sys.argv[1] if len(sys.argv)>1 else "test-clean.parquet",freeze=True)
