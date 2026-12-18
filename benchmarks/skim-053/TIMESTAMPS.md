# Milk Labs / ASR Research

## Skim 0.5.3 with and without word timestamps

The tests compare the same model on the same device. Only timestamp generation changes. The text-only paths skip alignment heads and word alignment and return an empty word list. They preserve greedy decoding, confidence routing, beam retries and transcript selection. They do not simply discard computed intervals. Both Python APIs default to timestamps on. Set `timestamps=False` in `fast_cpu.process` or `skim_fast.pipeline` for text only.

The workload is 256 unique [LibriSpeech test-clean](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean/test) clips from 39 speakers. Total duration is 1,356.1100625 seconds. The manifest lists all IDs and decoded waveform hashes. unique.py checks both the pinned source and the manifest. [LibriSpeech](https://www.openslr.org/12/) is by Panayotov, Chen, Povey and Khudanpur, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These are 0.1–11 second eligible English read-speech samples. Results do not establish equivalence on unseen inputs.

**CPU.** Four logical CPUs on AMD EPYC 9V74, PyTorch 2.11.0+cpu, FP32, duration-sorted batches of four, folded Hadamard transforms and projection reuse. The same batch runs both ways before moving on, with the first mode balanced over the 64 pairs. One warmup batch per mode is excluded. Aggregate throughput divides total duration by summed elapsed time across all 64 batches for each mode. The global sort, model loading, one-time weight folding, file I/O and scoring are excluded. This is one full sweep per mode. The local run used the pinned wheel extracted locally and cached model assets.

**T4.** One Tesla T4 on [Hugging Face Jobs](https://huggingface.co/jobs/themilkman216/6b25820d1ba84414f283f1f9), FP16, FP32 timing heads, CUDA graphs and pooled beam retries. The 256-item queue is sorted and processed in groups of 64. Each mode gets a full warmup, followed by six measured pairs with balanced order. Timing includes CUDA synchronization, sorting, preprocessing, decoding, retries, alignment when enabled and output assembly. Reported throughput divides total audio duration by median elapsed seconds. Loading, file I/O and scoring are excluded.

Raw text and routes are checked separately from word error rate. The CPU results are compared within each pair, and each T4 result against the first timestamped T4 output. Hashes of the complete timestamped outputs are also compared against prior runs on each respective device. WER uses total normalized word edits divided by 3,800 words, using the Transformers Whisper English normalizer with an empty spelling map. The earlier CPU and T4 outputs differed. Turning off timestamps cannot test timestamp parity because no intervals are emitted.

## Reproduce

Run `python summarize.py` to audit the logs and regenerate the CSVs. To rerun inference, use separate fresh directories with Linux, uv and Python 3.12. Run `bash reproduce.sh cpu` on a host with at least four CPUs and `bash reproduce.sh t4` on a T4 host with g++ and a CUDA 12.8 compatible driver. Review scripts first. Cloud compute may cost money. Collect cpu_pairs.csv, cpu.log and t4.log together and run summarize.py. The audit requires matching the recorded timestamped output hashes. The experimental optimizations are isolated to this package.

## Results

| Device | Timestamps on | Text only | Throughput gain | WER in both modes |
|---|---:|---:|---:|---:|
| CPU, four threads | 7.49× | 7.93× | 5.97% | 69/3,800 (1.816%) |
| T4, median | 408.29× | 491.33× | 20.34% | 68/3,800 (1.789%) |

Every transcript and route matched across modes on each device. Text only was faster in 52 of 64 CPU pairs and all six timed GPU pairs. The T4 ranged from 482.03× to 495.35× in text-only mode, and 395.09× to 412.54× with timestamps. For inference, use fast_cpu.fold once on the loaded CPU model and call fast_cpu.process with size=4 and reuse=True. For the T4 use skim_fast.pipeline with size=64. See the paired scripts for loading and arguments.
