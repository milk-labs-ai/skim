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

## Transcript clean-up (unreleased)

The `finalize` step on the main branch removes ellipses after Skim selects a transcript. The Open ASR normalizer turns "..." into a standalone "." token, which is scored as an inserted word. Because the step only edits selected text, we applied it to the stored predictions instead of decoding again. Against Skim 0.5.4, which already includes the 0.5.3 loop recovery, it removes 487 errors and lowers the seven-split mean from **5.0556% to 5.0364%**.

| Public split | 0.5.4 errors | With clean-up | 0.5.4 WER (%) | With clean-up WER (%) |
|---|---:|---:|---:|---:|
| AMI | 6,339 | 6,305 | 7.6978 | 7.6565 |
| Earnings22 | 780 | 780 | 5.0663 | 5.0663 |
| GigaSpeech | 29,044 | 28,914 | 7.3132 | 7.2805 |
| SPGISpeech | 21,352 | 21,034 | 2.2044 | 2.1716 |
| URGENT24 | 1,590 | 1,586 | 8.5737 | 8.5522 |
| Voice Arena Monsoon | 1,435 | 1,435 | 2.9364 | 2.9364 |
| VoxPopuli | 284 | 283 | 1.5972 | 1.5916 |
| **Seven-split mean** | **60,824** | **60,337** | **5.0556** | **5.0364** |

The 0.5.4 counts come from the [0.5.3 replay](https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano/blob/main/REGRESSION.md), which changed two AMI recordings. We decoded both again with 0.5.4 and the clean-up. Neither output contains an ellipsis or a loop, and each kept its 0.5.3 error count.

The loop cut changes no test transcript once the 0.5.3 recovery runs. It guards against runaway output that both decoding passes share. We chose the 10-repeat cutoff after inspecting test outputs, because lower cutoffs clipped real repeated speech such as "no" said eight times. On the [256-clip regression set](../benchmarks/skim-054) on a Tesla T4, one transcript changed: a trailing "..." was removed, and edits went from 68 to 67 of 3,800 words. Development experiments and error breakdowns are in [asr-research](https://github.com/themilkman216/asr-research/tree/main/experiments/skim_wer).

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
