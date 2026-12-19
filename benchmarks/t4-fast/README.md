# Experimental fast T4 path (work in progress)

A rewrite of the offline T4 queue (`SkimBatch("t4")`) that keeps the 0.5.4 weights, retry policy and
timestamp algorithm, measured with the `skim-054` benchmark (256 LibriSpeech test-clean clips, 1,356.11 s,
Hugging Face `t4-small`, warm passes).

| Version | Timestamped | Text only | Edits / 3,800 words | Notes |
|---|---|---|---|---|
| 0.5.4 (`SkimBatch`) | 408.6x | 488.6x | 68 | reference |
| FP16 rewrite, HF beam | 720x | 797x | 68 | 7,449 of 7,476 word times identical |
| + CUDA-graph beam search | 857x | 977x | 68 | same transcripts as the HF beam |
| + padding-free encoder, fused subsampler | 1,084x (min) / 1,021x (median) | 1,280x | 68 | 3 transcripts differ from 0.5.4 |

What changed:

- `skimfast.py`: weights dequantized once to FP16 with the Hadamard rotation, input scales, norm gains, the 0.5
  FFN factor, BatchNorm and the projector folded in. Encoder runs on all frames of the queue packed together
  (no padding); attention runs per length bucket. Decoder greedy and beam steps are captured as CUDA graphs over
  packed cross-attention memory, with row compaction as clips finish. Beam search reproduces transformers'
  vectorized beam search (4 beams, length penalty 1.0, early_stopping=False).
- `kern.py`, `kern_enc.py`: Triton kernels (no tensor-core dots, which Triton cannot use on sm_75).
- `align.cpp`: batched CTC forced alignment (port of torchaudio's) and the word-boundary placement, threaded.
- `i8gemm.cu`: CUTLASS INT8 GEMM with per-token x per-channel dequant, bias and residual fused in the epilogue
  (not wired in yet). Plain CUTLASS INT8 measured 43-58 TOPS on the encoder shapes vs 31-33 TFLOPS for FP16.
- Simulated INT8 (per-token activations, per-channel weights, no rotation) raised edits to 72 / 3,800, so INT8
  needs rotation or smoothing before it can be used.

Per-pass time at 1,084x: encoder 652 ms, greedy 157 ms, alignment heads 147 ms, beam 117 ms, frontend 75 ms,
targets 72 ms, subsampler 49 ms.

Run: `python bench.py skimfast 2` (paths in the scripts assume the sandbox layout under /tmp/w).
`setup_cuda.sh` installs nvcc 12.8 and CUTLASS for the INT8 kernels.
