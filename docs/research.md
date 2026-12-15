# How Skim got down to 220 MB

On one noisy recording, the four-bit model repeated a three-word sequence 206 times. The reference contained just 25 words. That single recording accounted for 81% of the increase in average word error rate we observed after quantization.

We kept the four-bit weights. We changed how Skim chooses a transcript when its first attempt looks unreliable.

Skim 0.5 is an English speech recognition model derived from [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/tree/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8). It retains the original 456 million parameters and the network that estimates word boundaries. Here’s how we chose the release configuration.

## Where the bytes went

| Weight download | Size | What changed |
| --- | ---: | --- |
| [Original Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/blob/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8/model.safetensors) | 912.15 MB | The starting checkpoint stores weights at 16-bit precision. |
| [Skim SafeTensors](https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano/blob/v0.5.2/model.safetensors) | 289.19 MB | Most weights use four bits each. Some components, including the word alignment network, retain higher precision. |
| [Skim compact](https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano/blob/v0.5.2/weights/model.r2z) | 219.94 MB | Lossless compression stores the same four-bit model in a smaller file. |

Quantization changes weight values and can change predictions. Lossless compression changes how those values are stored. Both Skim downloads restore the same model, so there’s no accuracy trade-off between them.

SafeTensors is the default. To save about 69 MB of download traffic, use `milk-asr --format compact --demo`. The compact loader writes a separate 289 MB cache file. These sizes cover weights only. Running the model requires additional memory.

## Why we retry some recordings

The first pass picks the most likely next token at each step. This is called greedy decoding. A locally plausible choice can lead the model into a loop. When the transcript is empty or the mean token log probability is at most −0.08, Skim runs the same model again, keeping up to four competing sequences at each step. This is called beam search. The second transcript replaces the first.

On seven public English Open ASR datasets, the retry ran on **6,619 of 69,884 inputs**. It costs extra computation on those recordings and adds no model weights. The effect varied by dataset.

| Dataset | Original Nano, greedy | Four-bit, greedy | Four-bit, selective retry | Fewer errors after retry |
| --- | ---: | ---: | ---: | ---: |
| AMI | 7.9043% | 8.0293% | 7.8727% | 129 |
| Earnings22 | 5.0468% | 5.0987% | 5.0533% | 7 |
| GigaSpeech | 7.3248% | 7.3286% | 7.3140% | 58 |
| SPGISpeech | 2.1742% | 2.2072% | 2.2054% | 18 |
| URGENT24 | 8.8919% | 9.8733% | 8.5630% | 243 |
| Monsoon | 2.8832% | 2.9630% | 2.9241% | 19 |
| VoxPopuli | 1.6141% | 1.6197% | 1.6085% | 2 |
| **Mean word error rate** | **5.1199%** | **5.3028%** | **5.0773%** | **476 total** |

Word error rate (WER) counts insertions, deletions and substitutions per reference word. Lower is better. Each dataset gets equal weight in the mean. The final column counts edits saved across the recordings, so larger datasets contribute more to that total.

The noisy recording from URGENT24 scored 208 errors on the first pass and 16 after the retry, matching the original model’s error count. The retry also saved **284 edits across the remaining inputs**. We kept the recording in every reported score.

The four-bit model with retries scored slightly better than the original greedy model on the seven-dataset mean. Weighting every reference word equally instead gives 3.9370% for Skim and 3.9246% for the original. The clearest result is that retrying improved the same four-bit model on all seven datasets. A comparison against the original model also changes the decoding method.

[Quantization and calibration](https://github.com/milk-labs-ai/skim/blob/v0.5.2/docs/model.md) · [Decoding code](https://github.com/milk-labs-ai/skim/blob/v0.5.2/milk_asr/policy.py) · [Run Skim locally](https://github.com/milk-labs-ai/skim/blob/v0.5.2/README.md)
