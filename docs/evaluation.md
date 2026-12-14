# English short-form speech recognition

Milk Labs evaluated the [Skim 0.5 checkpoint](https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano/tree/f860f2ea60257aa0683044a9f89afa240162fa10) on one NVIDIA H200 using BF16, PyTorch 2.11.0 and CUDA 12.8. The 0.5.2 loader uses the same packed weights and decoding policy. These are self-reported measurements on public splits used during development.

## Results

| Public split | WER (%) | RTFx |
|---|---:|---:|
| AMI | 7.8605 | 483.13 |
| Earnings22 | 5.0663 | 747.39 |
| GigaSpeech | 7.3132 | 1,145.57 |
| SPGISpeech | 2.2044 | 1,302.32 |
| URGENT24 | 8.5737 | 710.66 |
| Voice Arena Monsoon | 2.9364 | 1,004.57 |
| VoxPopuli | 1.5972 | 557.72 |
| **Seven-split mean WER and pooled speed** | **5.0788** | **1,116.82** |

The seven splits contain 69,884 decoded inputs. The scorer joins the 341 Earnings22 chunks into six calls. The headline WER is the unweighted mean of seven corpus WERs. Pooled speed divides total audio duration by total timed inference duration.

Two additional evaluations are reported separately.

| Additional split | WER (%) | RTFx | Entity match |
| --- | ---: | ---: | ---: |
| URGENT24 Clean | 4.2815 | 635.00 | — |
| VoiceCodeBench | 7.3097 | 524.42 | 86.44% |

VoiceCodeBench entity match uses the leaderboard's pinned Qwen judge for grading only. The judge counted 1,281 matches among 1,482 entities across 300 recordings.

## Measurement protocol

We used the same [conditional second pass](model.md) on every split, with clean transcription on SPGISpeech and verbatim elsewhere. Both passes and waveform processing count toward inference time. File reads, resampling, duration sorting, synthetic warmup, scoring and word alignment are excluded. This evaluation measures transcription accuracy and throughput. It does not establish word-boundary accuracy.

The reported wide profile used batches of 341–768 recordings on the core splits and up to 160 per beam pass. We selected it by pooled throughput. The standard profile scored 5.0737% at 999.91×. The additional splits had separate fixed batch sizes.

## Reproduction

The [evaluation wrapper](https://github.com/themilkman216/open_asr_leaderboard/tree/777411062fdcdb6cb90dc659f95e8a8b84d196e7/skim) pins the original model revision. We rescored stored predictions with the [Open ASR scorer](https://github.com/huggingface/open_asr_leaderboard/tree/f6efeee1dfb12e4bd1b1abda4a1471bd02d794f2). The wrapper starts a fresh worker for each split. The measured workers reused a loaded model across splits.

To preview the job commands without submitting GPU jobs, use a separate checkout.

```bash
git clone https://github.com/themilkman216/open_asr_leaderboard.git
cd open_asr_leaderboard
git checkout 777411062fdcdb6cb90dc659f95e8a8b84d196e7
RESULTS_BUCKET=example/preview DRY_RUN=1 PROFILE=wide bash skim/submit_jobs.sh
```

For an actual run, follow the wrapper's instructions for dependencies, credentials and a private results bucket. Running the full benchmark incurs GPU charges.
