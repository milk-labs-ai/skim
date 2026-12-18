# Installed-wheel regression test

Use a fresh directory per device. Copy this directory, install uv, curl and Python 3.12, and run `bash run.sh cpu` or `bash run.sh t4`. T4 also requires CUDA 12.8-compatible drivers and g++. The script checks the release wheel SHA-256 and fetches the pinned model assets. To test an existing wheel, place it in this directory first. Use normal Python without optimization so manifest assertions run.

The [frozen manifest](manifest.csv) covers 256 unique recordings from 39 speakers, 1,356.110 seconds of [LibriSpeech test-clean](https://huggingface.co/datasets/openslr/librispeech_asr/tree/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean/test). LibriSpeech by Panayotov, Chen, Povey and Khudanpur is [CC BY 4.0](https://www.openslr.org/12/). The test verifies the source and every decoded waveform. No transcript or reference participates in decoding.

Each device must match its own 0.5.3 baseline. The CPU reference comes from [the prior queue](../skim-053/validate.log) and T4 from [the prior FP16 runs](../skim-053/t4_pairs.csv). SHA-256 over the complete ordered JSON includes raw text, routing, word strings and all intervals. No timestamp rounding or tolerance is applied. Text-only output is checked against its own hash and against timestamped text and routes. Word edits are scored separately using the Whisper English normalizer with an empty spelling map and 3,800 normalized reference words.

The CPU run uses four logical CPUs on AMD EPYC 9V74, one 16-clip warmup per mode and one timed pass per mode. T4 uses one 256-clip warmup per mode then six timed passes per mode with balanced order and CUDA synchronization. Timing includes array validation, sorting, preprocessing, inference, retry selection, requested alignment, IPC where applicable and output assembly. It excludes file loading, setup, warmup and scoring. Throughput is audio seconds divided by elapsed seconds. These figures describe warmed queues of short read speech, with no guarantee for new inputs, hardware, software or batch composition.

## Results

| Device | Batch | Timestamps | Text only | WER in both modes |
|---|---:|---:|---:|---:|
| CPU, four workers | 4 | 11.09× | 11.99× | 69/3,800 (1.816%) |
| Tesla T4, median | 64 | 401.09× | 478.92× | 68/3,800 (1.789%) |

All 256 transcripts, routes and word intervals matched the respective timestamped baseline exactly. Both text-only modes preserved text and routes. The two devices have different reference outputs. Four of six timestamped T4 passes exceeded 400×. The range was 382.34–403.45×, so 400× was not a sustained minimum. CPU timing was a single pass per mode. Earlier 0.5.3 experiment speeds should not be interpreted as a paired timing comparison with this wheel.

Run `python audit.py` from this checkout to verify [CPU](cpu.log) and [T4](t4.log) measurements without inference. [Hugging Face job](https://huggingface.co/jobs/themilkman216/6b258a21b24e6835cb584daf). CPU used the installed wheel in a local target directory with cached assets. The T4 job installed the same wheel from an inline archive. Neither imported the GitHub benchmark implementations.

Wheel SHA-256 is `f1711a3158d2cf83e7fb089b7f8a59f820676b4ebca8b13858fb7dfaaf55b545`.
