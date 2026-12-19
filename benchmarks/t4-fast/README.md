# Fast T4 path for Skim 0.5.4

A rewrite of the offline T4 queue (`SkimBatch("t4")`) that keeps the 0.5.4 weights (the R2a W4 checkpoint),
retry policy and word-timestamp algorithm. Measured with the `skim-054` benchmark: 256 LibriSpeech test-clean
clips, 1,356.11 s of audio, one Hugging Face `t4-small` (T4, 70 W), timestamps on, median of warm passes.

**1,598x timestamped / 1,736x text-only, from 405x / 488x for 0.5.4, at the same 68 edits / 3,800 words.**
Over the full LibriSpeech test-clean and test-other sets it makes 1,926 edits where 0.5.4 makes 1,919 (67,533
words; 30 utterances better, 34 worse, sign test p = 0.71).

| Version | Timestamped | Text only | Edits / 3,800 words |
|---|---|---|---|
| 0.5.4 (`SkimBatch("t4")`) | 405x | 488x | 68 |
| FP16 rewrite: packed encoder, CUDA-graph greedy and beam, batched alignment | 1,053x | 1,232x | 68 |
| + INT8 encoder (Hadamard-rotated W8A8, CUTLASS GEMMs, fused quantizers) | 1,293x | 1,582x | 68 |
| + faster word-boundary head, beam retries overlapped with alignment | 1,519x | 1,637x | 68 |
| + unpadded encoder attention, pipelined upload, boundary head overlapped with greedy | 1,531x | 1,662x | 68 |
| + INT8 decoder, same rotation scheme, small-M GEMM tiles (`skim8`) | **1,598x** | **1,736x** | **68** |
| `skim8` with `SKIM_SUBK=1` (fused CUDA subsampler, not the default) | 1,665x | 1,809x | 70 |

The FP16 and first INT8 rows were measured on an earlier sandbox of the same flavor (0.5.4 measured 408x there);
the rest come from one sandbox on 2026-12-19. Run-to-run spread between processes is 1-3%. The `skim8` rows
were run from this folder as committed (`python bench.py skim8 6`).

## WER on the full test sets

All test-clean and test-other utterances of 0.1-11 s (the benchmark's length range: 2,106 of 2,620 and 2,544 of
2,939), timestamps on, 256 clips per call in dataset order, Whisper English normalizer (`wer.py`).

| Version | test-clean edits (WER) | test-other edits (WER) | Total |
|---|---|---|---|
| 0.5.4 (`SkimBatch("t4")`) | 583 (1.857%) | 1,336 (3.697%) | 1,919 |
| FP16 rewrite (`skimfast`) | 583 (1.857%) | 1,333 (3.688%) | 1,916 |
| INT8 encoder, FP16 decoder (`skim7`, `SKIM_SUBK=0`) | 588 (1.873%) | 1,330 (3.680%) | 1,918 |
| INT8 encoder and decoder (`skim8`, default) | 588 (1.873%) | 1,338 (3.702%) | 1,926 |
| `skim8` with `SKIM_SUBK=1` | 591 (1.883%) | 1,344 (3.719%) | 1,935 |

The fused CUDA subsampler (`cu/sub.cu`) rounds the SiLU output to FP16 inside the kernel. It is about 4% faster
end to end but consistently costs edits (also 70 vs 68 on the benchmark), so `skim8` uses the Triton kernel by
default. A variant that keeps the intermediate in FP32 matches the Triton kernel bit for bit but is no faster.

## What changed

- `fast/skimfast.py`: weights dequantized once with the Hadamard rotation, input scales, norm gains, the 0.5 FFN
  factor, BatchNorm and the projector folded in. Encoder runs on all frames of the queue packed together; decoder
  greedy and beam steps are CUDA graphs over packed cross-attention memory with row compaction as clips finish. Beam
  search reproduces transformers' vectorized beam search (4 beams, length penalty 1.0, early_stopping=False).
- `fast/enc8.py`, `fast/dec8.py`, `fast/i8.py`, `cu/i8gemm.cu`, `cu/qk.cu`: INT8 encoder and decoder. The residual
  stream is kept rotated by blockdiag(H128), folded into the weights; the online FWHT happens inside the fused
  per-token quantizers (RMS norm, SwiGLU, GLU + depthwise conv, attention output). Weights are int8 per output
  channel, activations int8 per token; dequant, bias and residual add are fused into the CUTLASS 2.x epilogue
  (EVT). Without the rotation, INT8 cost 4 edits on the benchmark (72); with it, none. The decoder picks 32x32,
  64x64 or 128x128 tiles by row count (`gbench.py`).
- `fast/skim6.py`, `fast/skim7.py`: varlen (unpadded) encoder attention, channels-last word-boundary head on a
  side stream overlapped with greedy decoding, beam retries in a thread overlapped with CTC alignment, pipelined
  pinned-memory upload.
- `fast/kern.py`, `fast/kern_enc.py`, `fast/kern_al.py`: Triton kernels for elementwise work and reductions (Triton
  3.6 can't use tensor cores on sm_75). `fast/align.cpp`: batched CTC forced alignment and word-boundary placement.

`fast/skim8.py` is the entry point: `skim8.load(model_dir).transcribe(wavs, timestamps=True)` returns the same
`(text, route, words)` rows as `SkimBatch.transcribe`. It takes 16 kHz clips of 0.1-11 s and runs 256 at a time;
longer clips raise an error rather than run untested.

## Where the time goes

`python phase2.py skim8` (897 ms per pass with a sync after each phase): encoder 425 ms, of which the INT8 GEMMs are
about 315 ms; greedy decoding 130 ms; cross-attention setup plus the word-boundary head 72 ms; frontend 60 ms;
alignment targets 60 ms; subsampler 50 ms; beam retries and their alignment 79 ms, partly hidden behind GPU work.

## Why not 2,800x

2,800x needs 484 ms per pass. The encoder alone is 12 TOPs of INT8 GEMMs per pass, and a 70 W T4 sustains about
38-40 TOPS on them, so they take about 300 ms before attention, norms and everything else. Greedy decoding is about
100 serial steps on top. What I tried to go further:

- 4-bit activations (W4A4 FFN, simulated, rotated): the model stops producing transcripts. W4 with A8 brings no
  speedup on Turing tensor cores.
- Fused CUDA subsampler: +4%, but 9 more edits over full LibriSpeech than the Triton kernel (above); off by default.
- Decoder cross-attention memory in int8 (`SKIM_KV8=1`): +0.6%, +1 edit on the benchmark; off.
- Encoder buckets of 32 or 16 clips: +1-2%, edits move to 69-70 from FP16 rounding; left at 64.
- Cross-attention block sizes and warps: within 5% (`xbench.py`); the kernel already runs at 220-240 GB/s.

Not tried: fusing SwiGLU into the gate/up GEMM epilogue (about 15 ms), overlapping decoding of early buckets with
encoding of later ones.

## Running it

On a fresh `t4-small` sandbox: `sh setup.sh` (Python env, Skim, pinned model files, data) and `sh setup_cuda.sh`
(nvcc 12.8 and CUTLASS 3.9.2 headers in /tmp/cuda; the CUDA kernels build on first import). Then, from this
folder, with `SKIM_MODEL` pointing at the model files (default /tmp/w/model):

```
python bench.py old 3          # 0.5.4 reference; the first run also writes ref_old.json for comparisons
python bench.py skim8 6        # speed, edits, and differences from 0.5.4
python phase2.py skim8         # per-phase times
python wer.py skim8 test-clean ts
```

`gbench.py`, `xbench.py` and `subtest.py` time the decoder GEMM shapes, the cross-attention kernel and the
subsampler variants.
