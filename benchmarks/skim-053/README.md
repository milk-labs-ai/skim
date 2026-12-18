# Skim 0.5.3 offline inference

This opt-in implementation uses the Milk Labs 0.5.3 wheel, unchanged SafeTensors weights and the existing retry policy. It leaves the installed package and its defaults alone. The queue is designed for throughput across many short English recordings. Single-clip latency and streaming were not measured.

## CPU results

| Configuration | Word timestamps | Seconds | Real-time factor (audio / elapsed) |
|---|---|---:|---:|
| Previous optimized, one process × four threads, batch 4 | On | 188.94 | 7.18× |
| Two workers × two threads, batch 8 | On | 135.85 | 9.98× |
| **Four workers × one thread, batch 4** | **On** | **115.18** | **11.77×** |
| Four workers × one thread, batch 4 | Off | 120.94 | 11.21× |

With timestamps enabled, four workers increased throughput by 64.0% and cut elapsed time by 39.0% versus the previous optimized path. All 256 transcripts, routes and word chunks matched exactly across timestamped runs. Text-only output matched the transcripts and routes. All modes scored 69 word edits over 3,800 words (1.816% WER). Text-only throughput fell 4.8% in this single comparison. Keep timestamps enabled when useful. The previous single-process comparison showed a different effect.

See [timings](queue_results.csv), [per-clip checks](regression.csv), [four-worker log](validate.log) and [two-worker log](wider.log).

## Run your own files

Use a fresh Linux x86-64 process with four available CPUs, Python 3.12 and uv. Run these commands inside this directory. The setup script downloads the 0.5.3 wheel and model assets from [revision 33159d7](https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano/tree/33159d7ec5284a3075a47be29774a5f22fca3b78) and verifies the wheel hash. Use mono 16 kHz files of 0.1 to 35 seconds each. Validation covered clips up to 11 seconds.

```bash
bash setup_cpu.sh skim
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
.venv-skim/bin/python example.py /path/to/clips/*.wav
.venv-skim/bin/python example.py --text-only /path/to/clips/*.wav
```

Each output line contains the file name, transcript, decoding route and word chunks. Text-only mode skips the alignment heads and returns an empty list. An incomplete alignment raises an error. Use bounded queues that fit in memory. Unpacked and folded FP32 weights require more RAM than the on-disk checkpoint.

The parent loads the model once and folds the Hadamard transforms into dense weights. Four forked workers share those weights via copy-on-write. Each uses one PyTorch thread, reuses the encoder output for alignment and caches the audio projection within each batch. We sort by length, form groups of four, dispatch the longest groups first and return results in caller order. Start the pool before CUDA, parallel tokenization or other threaded work. Avoid forking from a live multithreaded server. Use a standalone Linux CPU process.

## Reproduce and audit

Run `python3 audit_queue.py` to check the recorded hashes, times and per-clip comparisons. Run `bash run_queue.sh` in a fresh copy to rerun the search and validation. The scripts overwrite local benchmark logs. The [separate timestamp comparison](TIMESTAMPS.md) includes the previous four-thread CPU and T4 results, commands and limitations.

We screened seven schedules on 16 fixed [LibriSpeech validation excerpts](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/tree/5be91486e11a2d616f4ec5db8d3fd248585ac07a). Each row of search.log after the header lists workers, batch size, seconds, throughput and output equality against the first schedule. Each worker used four divided by worker count threads. The small queue underfills four workers at batch eight. We checked the fastest batch-four schedule and the fastest overall development schedule on the frozen test queue.

The 256 unique [LibriSpeech test-clean](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean/test) clips span 39 speakers and 1,356.110 seconds. See manifest.csv for waveform hashes. LibriSpeech by Panayotov, Chen, Povey and Khudanpur is licensed under [CC BY 4.0](https://www.openslr.org/12/). These measurements cover English read speech. Hardware, software, batch composition and audio can affect both throughput and numerical equivalence. The transforms can change rounding. Revalidate on your workload.

We used PyTorch 2.11.0+cpu, FP32 and four logical CPUs on AMD EPYC 9V74. Each mode had a 16-clip warmup and one timed pass. Order was four workers, previous optimized implementation, four workers text only, then two workers in a separate process. Timing includes sorting, process communication where used, preprocessing, decoding, retries, requested alignment and output assembly. Loading, weight folding, process startup, file I/O and scoring are excluded. These are point estimates. WER uses the Whisper English normalizer with an empty spelling map. Exact equality compares the unnormalized outputs, including routes, words and timestamps, with no tolerance. The two-worker check uses the complete serialized output hash.
