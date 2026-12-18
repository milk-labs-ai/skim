> Historical result on 64 recordings repeated four times. See [the 256-clip validation](README.md) for the independent test.

# Skim 0.5.3 on a single Tesla T4

**The packaged path cleared 400× real time on six of six warmed 256-request passes.** The slowest was 427.00×, the median was 432.92× and the fastest was 438.60×. Median wall time was 3.229 s for 1,397.9195 audio seconds. The median across four 64-request passes was 250.94×. The result depends on a backlog and does not imply 400× for individual recordings or every queue.

## Run

Use a fresh directory on Linux x86-64 with uv, Python 3.12, g++, one T4 and a driver supporting CUDA 12.8. Running on a rented GPU can incur charges. Review the scripts before execution.

```bash
bash reproduce.sh
.venv-skim/bin/python check_dp.py
.venv-skim/bin/python transcribe.py ./audio/*.wav
```

The benchmark downloads pinned model assets and public speech. The CLI accepts 1–256 files, each 0.1 to 11 seconds after resampling. Use one model per process and one queue at a time. For a persistent worker use the following after setup. Reuse the loaded model across calls. The first queue of each shape incurs setup and graph capture costs.

```python
import torch
from adapter import load
from skim_fast import pipeline
torch.set_num_threads(4)
model, processor = load("skim", "skim")
# wavs is a list of finite mono float32 NumPy arrays at 16 kHz.
results = pipeline(model, processor, wavs)
# Each item contains text, route and ordered word intervals in input order.
```

The measured function is pipeline in skim_fast.py. The convenience file CLI and combined reproduction script were assembled after the run. The Python file implementing the measured path is checked by SHA-256 in audit.py. To audit the original log without a GPU, run python audit.py. Running audit.py with a different log regenerates timings.csv for that run. The CSV includes round zero warmups, excluded from reported speeds.

## Test design and limits

The [Hugging Face T4 sandbox](https://huggingface.co/jobs/themilkman216/6b256c2d1ba84414f283bc70) ran Torch 2.11.0+cu128 and Transformers 5.27.0. The setup pins the Skim wheel and checkpoint revision. The CPU unpacks weights before FP16 GPU inference with FP32 alignment heads. Inputs are the 64 shortest clips from rows 1 through 72 of the [pinned validation extract](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/tree/5be91486e11a2d616f4ec5db8d3fd248585ac07a) of [LibriSpeech](https://www.openslr.org/12/) by Panayotov, Chen, Povey and Khudanpur, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). corpus.py checks the audio archive hash. This is one speaker reading English. The 256-request queue repeats the 64 clips four times and computes every request separately. No output reuse or deduplication. The timings and candidate selection use the same sample. This is an engineering benchmark, not an independent accuracy evaluation.

The reference was the previous T4 adapter at batch one, with 60 greedy and four beam outputs. Its WER was 26 edits in 843 normalized words (3.084%). Every confirmed output matched the raw string, route and entire ordered word list with exact start and end values. No tolerance. WER uses Transformers Whisper English normalization and total word edits. Reference text is used only for scoring. The check compares final decoded output and does not assert intermediate tensor or token identity. CPU and production Clippr parity were not tested here.

Timed calls include sorting, features, encoder, greedy decoding, all beam retries, alignment, output assembly and GPU synchronization. Loading, graph warmup, audio file reads, queue wait, comparison and scoring are excluded. Peak PyTorch allocation on the packaged 256-request passes was 4.45 decimal GB. The earlier 212.44× median is from a separate job. The previous path measured 214.37× in one warm timed pass here. The profile timers in the log are nested, so do not add them together.

## Changes and risks

1. Move log-mel extraction to the GPU while retaining the seeded CPU dither. The fixed prompt is for English verbatim mode.
2. Replay single-token decoder steps with bounded CUDA graphs and a masked KV cache. The graph has 96 total slots. If any row is still active, the batch reruns the standard decoder with its release limit. The decoder keeps EOS, confidence and release selection rules.
3. Sort by duration, run encoder batches of 64 and pool only policy-selected retries across the queue. Reuse encoder states for beam search and alignment.
4. Apply full-vocabulary log softmax before transferring the predicted transcript's CTC columns and blank. Run torchaudio forced alignment and a native word-boundary dynamic program. check_dp.py passed 1,000 seeded comparisons against the Transformers boundary algorithm, including ties and infeasible placements.

The optimized path is specific to this release, GPU and prompt. FP16, padding, GPU spectral calculations and log-sigmoid placement can affect unseen cases. The graph cache retains device buffers between calls. Use isolated processes and no concurrent calls. Incomplete alignment raises an error. Validate against the intended workload, including noisy, retry-heavy and diverse speech, before deployment. No weights or installed loaders are replaced.
