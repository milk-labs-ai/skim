# T4 inference for Skim and One Percent

Use the opt-in FP16 adapter for short English recordings on a 16 GB NVIDIA T4. It loads Skim 0.5.3 or One Percent from pinned releases and reuses the encoder for word timing. Start with batch size 1 if timestamp reproducibility matters. Larger batches are optional.

## Accuracy and output checks

All 24 combinations of model, batch size and timing path matched the corresponding batch-one T4 WER on this 64-recording sample. At a fixed batch size, encoder reuse preserved all transcript strings, decoding routes and ordered word intervals. Skim used beam search on three recordings. One Percent used greedy decoding throughout the scored set. On a separate noisy clip, Skim entered beam search and One Percent entered MBR voting. Reuse matched the separate alignment path for each, with 17 timed words. This single noisy example is outside the WER totals.

| Model | Errors / reference words | WER | Text differences vs CPU at batch 1 | Word timing differences vs CPU at batch 1 |
|---|---:|---:|---:|---:|
| Skim 0.5.3 | 31 / 1,023 | 3.03% | 0 / 64 | 2 / 64 recordings |
| One Percent | 25 / 1,023 | 2.44% | 1 / 64 | CPU baseline was text only |

Changing batch size preserved the transcript and routing on the T4 sample, but some word outputs differed. Counts below are recordings with any difference in the ordered word output versus T4 batch 1. The checks record hashes, so the magnitude of a timestamp change is unknown.

| Batch | Skim | One Percent |
|---:|---:|---:|
| 1 | 0 | 0 |
| 2 | 0 | 2 |
| 4 | 1 | 2 |
| 8 | 0 | 1 |
| 16 | 0 | 1 |
| 32 | 1 | 1 |

See [the full sweep](sweep.csv), [T4 output checks](checks.log) and [CPU comparisons](cpu.log). Run `python check_results.py` to validate the table inputs. The first pass on new input shapes took longer, so the sweep timings mix setup and execution. Use the controlled timings below for the speed comparison.

The [first job](https://huggingface.co/jobs/themilkman216/6b255cef1ba84414f28399f8) completed One Percent, including the noisy check. Its overall error status reflects an earlier Skim setup failure during tensor validation. The [corrected Skim run](https://huggingface.co/jobs/themilkman216/6b255dd41ba84414f2839bcf) completed separately. The supplied scripts use inference mode consistently and reject incomplete alignment. No incomplete alignments were reported during the sweep.

## Controlled T4 throughput

These results measure batches of similar-duration short clips after warmup. They do not predict latency for one long recording. The [paired job](https://huggingface.co/jobs/themilkman216/6b255ef31ba84414f2839e7d) used the same T4 for both models, with four timed pairs at each size after warming both paths. The order alternated within each batch size. Each call had to match the full baseline transcript, routing and ordered word output. See [individual times](steady.csv) and [recording IDs](steady.log).

The 32 clips closest to six seconds were ordered by distance from six seconds. Each size uses the first N clips, so the workload changes between sizes. All times include preprocessing, transcription, optional retries, alignment and GPU synchronization, with resident waveforms and a loaded model. Each speed is audio duration divided by median wall time. Speedup compares reuse to separate alignment within that row. VRAM is decimal GB allocated by PyTorch during the reuse path. Longer recordings, retries and other processes can require substantially more memory.

| Model | Batch | Audio s | Separate × real time | Reuse × real time | Reuse speedup | Reuse median s | GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Skim | 1 | 6.00 | 13.75 | 17.09 | 1.24× | 0.351 | 1.23 |
| Skim | 2 | 11.81 | 26.70 | 32.42 | 1.21× | 0.364 | 1.30 |
| Skim | 4 | 23.13 | 49.40 | 60.47 | 1.22× | 0.382 | 1.31 |
| Skim | 8 | 46.06 | 78.38 | 94.72 | 1.21× | 0.486 | 1.39 |
| Skim | 16 | 89.75 | 118.85 | 153.33 | 1.29× | 0.585 | 1.59 |
| Skim | 32 | 172.72 | 130.72 | 184.49 | 1.41× | 0.936 | 2.04 |
| One Percent | 1 | 6.00 | 9.85 | 11.93 | 1.21× | 0.503 | 4.37 |
| One Percent | 2 | 11.81 | 18.68 | 22.68 | 1.21× | 0.521 | 4.43 |
| One Percent | 4 | 23.13 | 35.24 | 43.03 | 1.22× | 0.538 | 4.45 |
| One Percent | 8 | 46.06 | 45.20 | 58.15 | 1.29× | 0.792 | 4.52 |
| One Percent | 16 | 89.75 | 56.45 | 79.90 | 1.42× | 1.123 | 4.73 |
| One Percent | 32 | 172.72 | 56.78 | 91.01 | 1.60× | 1.898 | 5.17 |

## Run on a T4

Use a fresh checkout of this folder, Linux x86-64, Python 3.12, Bash, uv and a driver compatible with CUDA 12.8. Run the commands from this folder. Review the scripts first. Setup downloads public pinned releases, checks the Skim wheel and the One Percent files, and creates isolated environments. For One Percent, the preparation script generates local copies of the loader and voting decoder. The latter moves the inputs to the selected device and uses FP16 for T4 inference.

```bash
bash setup.sh skim
.venv-skim/bin/python transcribe.py skim sample.wav

bash setup.sh one
.venv-one/bin/python transcribe.py one sample.wav
```

Each command accepts one or more local audio paths. Input is downmixed and resampled to 16 kHz. Use 0.1–35 second clips. Keep one recording per file and split longer recordings before using this example. Output is JSON Lines, in input order. The CLI defaults to one recording at a time and returns word timestamps for both models. One Percent's original loader returns text only.

- Use `--separate` to run a second encoder pass for timing, or `--text-only` to skip alignment.
- Use `--batch-size 4` with multiple paths to try parallel inference. Group similar durations for less padding. Check accuracy on your own data before using larger batches. Batch size and ordering can affect padding, rounding, confidence routing and random draws.
- The adapter expands quantized matrices on CPU before transferring FP16 parameters to the GPU. Allow host RAM for loading. It keeps the timing heads in FP32. Skim retains 0.5.3 repetition safeguards and still handles a beam retry separately. One Percent keeps the original entropy threshold and 12 draws. Its existing voting pass already shares the encoder. The reuse comparison here removes the extra pass for optional word timing.
- The legacy loaders, weights, CPU behavior and BF16 defaults remain unchanged. This is a standalone T4 path. It does not change the hardware selection inside a previously installed wheel.

## Reproduce the measurements

Run the corresponding commands in this directory after setup. Each evaluation downloads a pinned public audio extract and checks its SHA-256. Run one model at a time. GPU execution may incur charges.

```bash
.venv-skim/bin/python evaluate.py skim
.venv-one/bin/python evaluate.py one
.venv-skim/bin/python cpu_reference.py skim
.venv-one/bin/python cpu_reference.py one
.venv-skim/bin/python -m unittest test_adapter
```

The comparison uses recordings 1 through 64 (zero-based) of the pinned [LibriSpeech validation extract](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/tree/5be91486e11a2d616f4ec5db8d3fd248585ac07a), sorted by sample count. Row 0 with additive noise is a separate retry check. [LibriSpeech](https://www.openslr.org/12/) by Panayotov, Chen, Povey and Khudanpur is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No recordings are redistributed here.

Each configuration warms up on one batch, then times one synchronized pass over 421.995 seconds of resident audio. Timing includes preprocessing, decoding, retries and word alignment. Loading, file I/O, and scoring are excluded. Real-time factor here means audio seconds divided by elapsed seconds, so larger is faster. Peak memory is PyTorch peak allocated bytes including warmup. The benchmark is a single sweep, so small speed differences may be noise.

WER is total word edits divided by 1,023 normalized reference words. Both sides use the Transformers Whisper English normalizer with an empty spelling map. Reference text is used only for scoring. The comparison checks text, routing and the entire ordered word output via SHA-256 prefixes (80 bits). CPU checks use Skim 0.5.3 FP32 and the One Percent CPU BF16 adaptation. CPU outputs do not establish equivalence with the published GPU leaderboard. This one-speaker diagnostic cannot establish general WER parity.

For the controlled speed comparison run `.venv-skim/bin/python steady.py skim` or `.venv-one/bin/python steady.py one`. The timing and WER tests measure different workloads. Keep both when comparing hardware.
