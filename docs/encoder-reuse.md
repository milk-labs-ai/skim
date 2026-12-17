# Reuse the encoder for word timestamps

The CPU source path in this checkout reuses the first encoder pass when
`Skim.transcribe` requests timestamps. The published 0.5.2 wheel still runs
alignment separately. No weights, decoding thresholds or timestamp rules change.

## Check another recording

From the root of this checkout with the package dependencies installed, run

```bash
python -m benchmarks.encoder_reuse
python -m benchmarks.encoder_reuse --threads 4 --pairs 6 short.wav long.wav
```

The first command uses the packaged sample. Pass `--model /path/to/skim` to use
local assets. The benchmark warms both paths, alternates which goes first,
and prints medians in milliseconds as CSV. The baseline transcribes without
timestamps and then runs the standalone aligner on the same waveform. Both
paths use the same loaded CPU model. Each timed output must exactly match
the baseline warmup, including text, every word interval, confidence and
retry decision. Loading the model and reading files are outside the timer.

## Apply this pattern elsewhere

1. Trace the encoder calls for one request. Only reuse states if the audio,
   preprocessing, chunk boundaries, model and masks agree.
2. Retain just the requested intermediate layers alongside the original
   features, mask and chunk indices. Keep them local to the request. Avoid
   retaining layers when timestamps are disabled.
3. Align the final text after confidence routing. A beam retry may replace
   the first transcript and still runs its own encoder. Skip alignment for
   empty output.
4. Compare complete outputs before measuring latency. Include silence,
   retries, noisy speech and multi-window inputs. Measure memory separately
   before extending this to larger batches or accelerators.

The initial 0.5.2 CPU prototype reduced the sum of the four clip medians
from 18.476 s to 13.256 s (1.39×) over 65.73 s of single-speaker LibriSpeech
audio on four EPYC 9V74 CPU threads. All 24 pairs matched exactly. All four
clips used greedy decoding. Benchmark your own workload before extrapolating
to other speakers, retry rates or devices.
