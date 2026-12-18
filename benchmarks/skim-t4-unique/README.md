# Skim 0.5.3 on a T4 with 256 unique recordings

**The optimized T4 path failed both release checks on 256 unique LibriSpeech test-clean clips.** Five of six timed passes reached 400×. The median was 413.39× and the slowest was 396.65×. Batch-one WER was 69/3,800 (1.816%) and optimized WER was 68/3,800 (1.789%). One transcript changed and six other recordings had 10–20 ms word-boundary shifts. Keep the optimized path experimental. The default loader and weights are unchanged.

| Check | Result |
|---|---|
| Throughput by timed pass | 414.50×, 396.65×, 413.97×, 413.50×, 413.28×, 412.27× |
| Median elapsed time | 3.280 s for 1,356.11 s of audio |
| Peak allocated GPU memory | 4.18 GB |
| Identical raw transcripts | 255 / 256 |
| Identical routes | 256 / 256 (247 greedy, 9 beam) |
| Identical numeric word intervals | 250 / 256 recordings |
| Identical complete word output | 249 / 256 recordings |

All six passes and the warmup produced the same candidate digest. The single error reduction does not establish an accuracy gain. All seven output differences count against exact equivalence. The transcript change on `4992-41806-0011` affected a word label with the same interval. Five other recordings shifted one boundary by 10 ms and `6829-68771-0030` shifted one start by 20 ms. The [run log](validation.log) lists each pair of intervals.

[Timing CSV](passes.csv) · [Per-clip checks](clips.csv) · [Manifest](manifest.csv) · [Audit](audit_unique.py)

## Follow-up checks

The [diagnostic run](diagnose.log) compared full output hashes on the same 256 clips. With the earlier adapter, sorted batches of 64 and grouped retries, six clips differed from batch one. Four of those clip IDs were also among the seven differences above. Replacing GPU feature extraction with the original CPU frontend in the optimized path still left seven mismatches, though the set of affected IDs changed. These checks show sensitivity to batching and the frontend. They do not isolate a single cause. The final LABEL line compares the CPU-feature variant with batch one, not the timed candidate. Run `.venv-skim/bin/python diagnose.py` after the main benchmark to repeat these untimed checks.

## What was tested

Skim 0.5.3 on one NVIDIA Tesla T4 using PyTorch 2.11.0+cu128, Transformers 5.27.0, English verbatim mode and word timestamps. This is the opt-in [optimized runtime](skim_fast.py) measured in the [earlier benchmark](EARLIER.md). It uses existing weights, FP16 inference, FP32 timing heads, GPU feature extraction, decoder CUDA graphs, compact CTC transfers, native word boundary placement and pooled beam retries. The script checks the runtime hash before inference. The baseline is the [T4 adapter](adapter.py) on the same device with batch one, encoder reuse, release retry policy and original alignment. No cross-device comparison is implied.

The old 432.92× figure was measured on 64 short recordings repeated four times. This test has 256 unique recordings from 39 speakers totaling 1,356.1100625 seconds. All come from [LibriSpeech test-clean](https://huggingface.co/datasets/openslr/librispeech_asr/blob/main/clean/test/0000.parquet), a different split from the earlier validation sample. It is public English read speech and is not representative of all creator recordings.

Before inference, [unique.py](unique.py) sorted IDs by SHA-256 and took the first 256 eligible mono 16 kHz recordings between 0.1 and 11 seconds with distinct hashes of decoded little-endian float32 PCM. It verifies the pinned source file, then rebuilds and compares the [frozen manifest](manifest.csv) byte for byte. No audio, transcripts, model weights or credentials are included. The audio is by Panayotov, Chen, Povey and Khudanpur, [LibriSpeech](https://www.openslr.org/12/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Timing and correctness

One offline queue of 256 waveforms is sorted by duration within each call and split into four groups of 64. Output order is restored. CUDA synchronization brackets the timed call. The clock includes preprocessing, encoder, decoder, retries and word alignment. Startup, file I/O, reference generation, scoring and queue wait are excluded. Round zero warms the full path. All six later passes count. Throughput is audio seconds divided by wall seconds. 400× requires at most 3.390275 seconds per pass.

Each pass compares every transcript, routing decision and ordered word list including start and end times by exact equality. No tolerance or text normalization is used for those checks. WER uses total Levenshtein edits over total reference words after Transformers Whisper English normalization with an empty spelling map. Reference text is used only for scoring. Output digests check repeatability. Per-clip hashes include text, route and ordered words. The speed gate requires every timed pass to reach 400×. The correctness gate requires identical outputs and WER.

## Reproduce

For an offline audit, run `python audit_unique.py` with Python 3.12. A nonzero exit indicates a failed gate or inconsistent records. For the full benchmark use a fresh copy of this directory on Linux x86-64 with Python 3.12, uv, g++, a T4 and a driver supporting CUDA 12.8. Review the scripts before execution. Cloud GPU time may incur charges. The full run downloads the pinned model and data and replaces local result files.

```bash
bash run_unique.sh
```

The [T4 run](https://huggingface.co/jobs/themilkman216/6b257164b24e6835cb5809cc) used the included benchmark script. The shell wrapper also runs a standalone native boundary test. Use a single loaded model and one queue at a time. The graph cache is process-local. Performance on unseen durations, retries, languages or devices is unverified. See [earlier implementation notes](EARLIER.md) for the capture limits and fallback behavior.
