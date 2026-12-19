# Skim 0.5.4 batch transcription

The wheel includes `SkimBatch` for offline English verbatim transcription. It loads the same pinned model data as `Skim`. Use a fresh Python 3.12 environment on Linux. Install the matching PyTorch build first.

```bash
# CPU. For a Tesla T4, replace /cpu with /cu128 and install g++.
python -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install "https://github.com/milk-labs-ai/skim/releases/download/v0.5.4/milk_asr-0.5.4-py3-none-any.whl#sha256=f1711a3158d2cf83e7fb089b7f8a59f820676b4ebca8b13858fb7dfaaf55b545"
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
```

Save the following as `transcribe.py`. Run `python transcribe.py cpu clips/*.wav` or `python transcribe.py t4 clips/*.wav`.

```python
import sys
from milk_asr import SkimBatch

if __name__ == "__main__":
    device, *files = sys.argv[1:]
    with SkimBatch(device=device) as recognizer:
        for start in range(0, len(files), 256):
            batch = files[start:start + 256]
            rows = recognizer.transcribe(batch, timestamps=True)
            for path, (text, route, words) in zip(batch, rows, strict=True):
                print(path, text, route, words)
```

Each call accepts 1–256 clips, each 0.1–11 seconds. Use audio file paths, encoded bytes or mono floating-point arrays at 16 kHz. Inputs are sorted by duration and returned in caller order. Each result contains the transcript, decoder selection and a list of word dictionaries with text and timestamp pairs in seconds. An incomplete alignment raises an error. Set `timestamps=False` to skip alignment and receive an empty list. Keep the context open across calls to reuse the model and warmed caches. For offline use, pass `model_id="/path/to/model", local_files_only=True` with the SafeTensors and processor assets.

- **CPU** uses four single-threaded workers, batches of four, FP32 folded weights, cached projections and encoder reuse. Start in a dedicated Linux process before starting threads or initializing CUDA. This API sets the parent PyTorch intra-op thread count to one and forks worker processes. Set OMP_NUM_THREADS and MKL_NUM_THREADS to 1 before launching. Allow RAM for unpacked weights and temporary buffers.
- **Reduced precision** is an opt-in for the CPU queue: `SkimBatch("cpu", reduced_precision=True)`. On CPUs with AMX, the products of the encoder, the alignment heads and the decoder's encoder-frame projections then keep a 16-bit significand of each activation instead of FP32's 24 bits. It is faster, but results no longer track FP32 arithmetic, so a near tie between two words can resolve differently. The default keeps FP32-level accuracy.
- **T4** uses CUDA FP16, FP32 alignment heads, batches of 64, graph replay and pooled beam retries. Use one process per GPU and serialize calls. Timestamped runs compile the bundled word-boundary helper with g++ in a private temporary directory on first use. The CUDA graph cache is scoped to each recognizer. The first batch can be slower.
- **Existing clients** can continue using `Skim` and the CLI for single files and longer recordings. Their device selection is unchanged. Use `SkimBatch("t4")` explicitly for T4 acceleration.

See the [installed-wheel validation](../benchmarks/skim-054/README.md) for measurements, limits and reproduction instructions.
