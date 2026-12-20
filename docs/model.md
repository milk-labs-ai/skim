# How Skim works

The base model is [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/tree/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8). See the [Cohere technical report](https://cohere.com/research/papers/cohere-transcribe-2-0-robust-speech-recognition-with-timestamps-2026-12-07) for upstream training and alignment objectives. This package exposes English transcription.

## Weights and inference

The model has a 24-layer FastConformer encoder, a four-layer autoregressive Transformer decoder and a word alignment network. Counting tied embeddings once gives 455,948,663 parameters. This count includes the alignment head and excludes quantization scales and non-parameter buffers.

Skim uses a frozen R2a checkpoint. Its [quantization configuration](https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano/blob/v0.5.2/02_r2a_w4/quant_config.json) specifies 128-element Hadamard blocks, symmetric four-bit GPTQ groups of 128 and four-bit embeddings. Each packed byte stores two four-bit weights. Some tensors retain higher precision. The Python loader reconstructs dense weights for computation. No adapter or teacher is loaded.

- The [asset resolver](../milk_asr/assets.py) pins a Hub revision and checks hashes for weights, configuration and tokenizers.
- [SafeTensors](https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano/tree/v0.5.2) is the default. For smaller transfers, the [compact codec](../milk_asr/codec.py) reverses lossless packing and verifies the restored checkpoint. The [conversion script](../convert_skim.py) checks tensor names, shapes, dtypes and bytes when exporting the compact checkpoint to SafeTensors.
- The [decoding policy](../milk_asr/policy.py) first runs greedy decoding. If the result is empty or the mean log probability is at most −0.08, a four-beam pass replaces it. The score describes the first pass and is not a probability that the final text is correct.
- After selection, `policy.finalize` removes ellipses ("..." and "…") and keeps one copy of any one- to three-word phrase repeated 10 or more times in a row. Timestamps describe the cleaned text.
- The [alignment code](../milk_asr/model.py) times the selected transcript with the model's timestamp and boundary heads. Some tokens, including isolated punctuation, can lack timings.

## Quantization calibration

We reconstructed the 256 calibration clips from the archived selection code and two frozen manifests. Each manifest was read in file order, skipping blank lines. The sampler used a single Python random number generator across both shuffles.

```python
import random

def calibration_rows(ami_fit, ls_fit):
    rng = random.Random(42)
    ami, libri = list(ami_fit), list(ls_fit)
    rng.shuffle(ami)
    rng.shuffle(libri)
    return ami[:128] + libri[:128]
```

| Source | Source rows | Selected | SHA-256 of source JSONL |
| --- | ---: | ---: | --- |
| AMI train, `ami_fit` | 19,962 | 128 | `b1f62242938f476e38e97dcf00dd7867bc8c0edef3402450bb24d6104968bf60` |
| LibriSpeech train-clean-100, `ls_fit` | 26,642 | 128 | `50af4de7740394c31e1a06f9e6ce146fde11f209b79318154f8a6f57785ea698` |

All 256 selected utterance IDs were unique. We found zero exact ID matches against the 69,884 inputs in the [seven public benchmark splits](evaluation.md). This comparison would miss identical audio stored under different IDs. It does not audit the original pretraining corpus. The source manifests contain transcripts and local paths and are excluded from this distribution.
