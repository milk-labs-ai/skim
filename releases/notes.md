## Offline English transcription on CPU and Tesla T4

Install the wheel below with Python 3.12. For T4 install CUDA 12.8 PyTorch 2.11 and matching torchaudio first. Timestamp alignment on the T4 requires g++.

```bash
python -m pip install "https://github.com/milk-labs-ai/skim/releases/download/v0.5.4/milk_asr-0.5.4-py3-none-any.whl#sha256=f1711a3158d2cf83e7fb089b7f8a59f820676b4ebca8b13858fb7dfaaf55b545"
```

```python
from milk_asr import SkimBatch

with SkimBatch("cpu") as model:  # use "t4" on a Tesla T4
    rows = model.transcribe(["first.wav", "second.wav"], timestamps=True)
```

Use a fresh Linux process and 1–256 recordings of 0.1–11 seconds each. The CPU path forks four single-threaded workers. T4 processes groups of 64 with FP16 and CUDA graphs. Set `timestamps=False` for text only. The single-file interface and model weights remain unchanged.

| Device | With timestamps | Text only | WER |
|---|---:|---:|---:|
| Four logical CPUs, one pass | 11.09× | 11.99× | 1.816% |
| Tesla T4, median of six | 401.09× | 478.92× | 1.789% |

All 256 transcripts, decoding routes and word intervals matched the respective 0.5.3 device baselines exactly. Timestamped T4 throughput ranged from 382.34× to 403.45×. Two passes fell below 400×.

[Setup and usage](https://github.com/milk-labs-ai/skim/blob/v0.5.4/docs/batch.md) · [Reproduction, logs and limitations](https://github.com/milk-labs-ai/skim/tree/v0.5.4/benchmarks/skim-054) · [T4 job](https://huggingface.co/jobs/themilkman216/6b258a21b24e6835cb584daf)
