# Fast T4 path for Skim 0.5.4

A rewrite of the offline T4 queue (`SkimBatch("t4")`) that keeps the 0.5.4 weights (the R2a W4 checkpoint),
retry policy and word-timestamp algorithm. Measured with the `skim-054` benchmark: 256 LibriSpeech test-clean
clips, 1,356.11 s of audio, one Hugging Face `t4-small` (T4, 70 W), timestamps on, median of warm passes.

**1,665x timestamped / 1,813x text-only, from 405x / 486x for 0.5.4**, at 70 edits / 3,800 words (68 for 0.5.4).
On the full LibriSpeech test sets the WER moves by WERDELTA (table below).

| Version | Timestamped | Text only | Edits / 3,800 words |
|---|---|---|---|
| 0.5.4 (`SkimBatch("t4")`) | 405x | 486x | 68 |
| FP16 rewrite: packed encoder, CUDA-graph greedy and beam, batched alignment | 1,053x | 1,232x | 68 |
| + INT8 encoder (Hadamard-rotated W8A8, CUTLASS GEMMs, fused quantizers) | 1,293x | 1,582x | 68 |
| + faster word-boundary head, beam overlapped with alignment | 1,519x | 1,637x | 68 |
| + unpadded encoder attention | 1,526x | 1,650x | 68 |
| + fused CUDA subsampler conv, pipelined upload, boundary head overlapped with greedy (`skim7`) | 1,615x | 1,742x | 70 |
| + INT8 decoder, same rotation scheme, small-M GEMM tiles (`skim8`) | **1,665x** | **1,813x** | 70 |

The FP16 and first INT8 rows were measured on an earlier sandbox of the same flavor (0.5.4 measured 408x there);
the rest come from one sandbox on 2026-12-19. Run-to-run spread is about 1%. The edits move from 68 to 70 with the
fused subsampler, whose FP16 rounding differs slightly from cuDNN's; the full-test-set check below covers that.

## WER on the full test sets

All test-clean and test-other utterances of 0.1-11 s (the benchmark's length range), timestamps on, 256 clips per
call in dataset order, Whisper English normalizer (`wer.py`).

WERTABLE

## What changed

- `fast/skimfast.py`: weights dequantized once with the Hadamard rotation, input scales, norm gains, the 0.5 FFN
  factor, BatchNorm and the projector folded in. Encoder runs on all frames of the queue packed together; decoder
  greedy and beam steps are CUDA graphs over packed cross-attention memory with row compaction as clips finish. Beam
  search reproduces transformers' vectorized beam search (4 beams, length penalty 1.0, early_stopping=False).
- `fast/enc8.py`, `fast/dec8.py`, `fast/i8.py`, `cu/i8gemm.cu`, `cu/qk.cu`: INT8 encoder and decoder. The residual
  stream is kept rotated by blockdiag(H128), folded into the weights; online FWHT happens inside the fused
  per-token quantizers (RMS norm, SwiGLU, GLU + depthwise conv, attention output). Weights are int8 per output
  channel, activations int8 per token; dequant, bias and residual add are fused into the CUTLASS 2.x epilogue
  (EVT). Without the rotation, INT8 costs 4 edits on the benchmark (72); with it, none.
- `fast/skim6.py`, `fast/skim7.py`: varlen (unpadded) encoder attention, channels-last word-boundary head on a
  side stream overlapped with greedy decoding, beam retries in a thread overlapped with CTC alignment, pipelined
  pinned-memory upload. `cu/sub.cu` fuses the subsampler's first conv, SiLU and depthwise conv.
- `fast/kern.py`, `fast/kern_enc.py`, `fast/kern_al.py`: Triton kernels for elementwise work and reductions (Triton
  3.6 can't use tensor cores on sm_75). `fast/align.cpp`: batched CTC forced alignment and word-boundary placement.

`fast/skim8.py` is the entry point: `skim8.load(model_dir).transcribe(wavs, timestamps=True)` returns the same
`(text, route, words)` rows as `SkimBatch.transcribe`. It takes 16 kHz clips of 0.1-11 s and runs 256 at a time.

## Where the time goes (skim8, 874 ms per pass with a sync after each phase)

Encoder 424 ms (of which INT8 GEMMs 315 ms), greedy decoding 130 ms, cross-attention setup plus the
word-boundary head 73 ms, frontend 58 ms, alignment targets 58 ms, subsampler 42 ms, alignment and beam
retries mostly hidden behind GPU work.

## Why not 2,800x

2,800x needs 484 ms per pass. The encoder alone is 12 TOPs of INT8 GEMMs per pass, and a 70 W T4 sustains
about 38-40 TOPS on them, so they take about 300 ms before attention, norms and the rest. Greedy decoding is
about 100 serial steps. What I tried to get further:

- 4-bit activations (W4A4 FFN, simulated, rotated): the model stops producing transcripts. A8 with W4 brings no
  speedup on Turing tensor cores.
- Decoder cross-attention memory in int8 (`SKIM_KV8=1`): +0.6% speed, +1 edit, left off.
- Encoder buckets of 32 or 16 clips: +1-2%, edits move between 69 and 70 from FP16 rounding, left at 64.
- Cross-attention block sizes and warps: within 5% (`xbench.py`); the kernel already runs at 220-240 GB/s.

Ideas not tried: fusing SwiGLU into the gate/up GEMM epilogue (about 15 ms), overlapping decoding of early
buckets with encoding of later ones.

## Running it

On a fresh `t4-small` sandbox: `sh setup.sh` (Python env, Skim, pinned model files, data) and
`sh setup_cuda.sh` (nvcc 12.8 and CUTLASS 3.9.2 headers in /tmp/cuda; the CUDA kernels build on first import).
Then, from this folder, with `SKIM_MODEL` pointing at the model files (default /tmp/w/model):

```
python bench.py old 3      # 0.5.4 reference, also writes ref_old.json for the comparisons
python bench.py skim8 3    # speed, edits, and differences from 0.5.4
python phase2.py skim8     # per-phase times
python wer.py skim8 test-clean ts
```

`gbench.py` and `xbench.py` time the decoder GEMM shapes and the cross-attention kernel.
