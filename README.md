<p align="center"><img src="docs/skim.svg" width="130" alt="Milk Labs" /></p>

# Skim

**English speech recognition with word timestamps, running locally on CPU or CUDA.** Skim 0.5.5 is a 4-bit derivative of [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano). It has 456 million parameters. The default SafeTensors weights take 289 MB on disk.

**New in 0.5.5** — Final transcripts drop ellipses and runaway repeated phrases, which lowers the seven-split mean WER from 5.0556% to 5.0364%. See [evaluation](docs/evaluation.md).

**In 0.5.4** — Use `from milk_asr import SkimBatch` for offline CPU or Tesla T4 batches. See the [batch guide](docs/batch.md) and [earlier measurements](benchmarks/skim-053/README.md). The standard `Skim` interface remains available.

[Try Skim in your browser](https://huggingface.co/spaces/milk-labs/skim) · [Model and weights](https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano) · [Notebook](Try-Skim.ipynb) · [Benchmarks](docs/evaluation.md) · [How Skim got down to 220 MB](docs/research.md)

The browser demo plays a sample immediately. To transcribe your own clip, choose a file up to 15 seconds long and select **Transcribe on device**. This downloads the model and processes your audio in the browser.

## Run the example

Start with Python 3.12 in a fresh virtual environment. For a CPU-only install on Linux, [install PyTorch first](#cpu-only-installation-on-linux). Then run these commands in your terminal.

```bash
python -m pip install "https://github.com/milk-labs-ai/skim/releases/download/v0.5.5/milk_asr-0.5.5-py3-none-any.whl#sha256=961d8526b1edff7e5a9ae8032a2cf5f5cf635c2f9a654ab7bb9c14512c2046e9"
milk-asr --demo
```

The first call downloads about 293 MB of weights and processor files from Hugging Face. No account or API key is required. The loader checks each file against a pinned SHA-256 digest. The bundled [synthetic recording](milk_asr/example.flac) should produce this transcript.

> The train leaves at nine in the morning. Please meet me at the station.

## Transcribe a recording

```bash
milk-asr recording.wav
milk-asr --offline --mode clean first.wav second.flac
```

Each line of output is a JSON object. The default mode keeps fillers and repetitions. Clean mode asks the model to omit them. Use `--text-only` to skip word alignment. Start with a short, clear WAV or FLAC file.

```python
from milk_asr import Skim

model = Skim.from_pretrained()
result = model.transcribe("recording.wav")
print(result.text)

for word in result.words:
    start, end = word["timestamp"]
    print(f"{start:.2f}–{end:.2f}  {word['text']}")
```

Word times are seconds from the start of the recording. For the sample, the first two words on CPU were `The` (0.19–0.28 s) and `train` (0.28–0.60 s). Review names, numbers and boundaries against the audio. Skim does not identify speakers.

| Goal | Command-line option | Python option |
| --- | --- | --- |
| Run on CPU | `--device cpu` | `Skim.from_pretrained(device="cpu")` |
| Reduce encoder memory | `--low-memory` | `Skim.from_pretrained(low_memory=True)` |
| Download the 220 MB compact weights | `--format compact` | `Skim.from_pretrained(format="compact")` |
| Use a cached model | `--offline` | `Skim.from_pretrained(local_files_only=True)` |
| Skip alignment | `--text-only` | `model.transcribe(path, timestamps=False)` |
| Request clean text | `--mode clean` | `model.transcribe(path, mode="clean")` |

Offline use requires a previous download of the selected format. The compact file restores the same packed model into a separate 289 MB cache file. Runtime memory exceeds the download size. Automatic device selection uses BF16-capable CUDA when available and otherwise uses FP32 on CPU.

See [model architecture and calibration](docs/model.md) for details, or the [Transformers pipeline example](https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano#transformers-pipeline) for integration with an existing ASR application.

## Performance

Milk Labs measured **5.0788% mean word error rate** across seven public English short-form splits and **1,116.82× pooled real-time throughput** with a batched H200 evaluator. We used these public splits during development. The timing excludes word alignment. These measurements describe that evaluator, and browser or single-file performance will differ. The 0.5.3 loop recovery brought the seven-split mean to 5.0556%. The 0.5.5 transcript clean-up lowers it to 5.0364%. See [split scores and reproduction instructions](docs/evaluation.md).

## CPU-only installation on Linux

Install the CPU wheels before installing Skim to avoid pulling in CUDA dependencies.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchaudio==2.11.0
```

## Development

From the root of a checkout, install the local package and run the offline tests.

```bash
python -m pip install .
python -m unittest discover -s tests
python export_pipeline.py
```

The export script combines the loader modules into `modeling_skim.py` for Hugging Face. The optional `python tests/parity.py` test executes the [tagged Hub pipeline](https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano/blob/v0.5.2/modeling_skim.py) with `trust_remote_code=True`. Review the code before running it. The test compares the transcript and all 14 word intervals with the Python package.

The [browser implementation](https://huggingface.co/spaces/milk-labs/skim/tree/main) includes the JavaScript source, WebAssembly kernels and a local smoke test. The [release manifest](https://huggingface.co/milk-labs/skim-0.5_cohere-transcribe-2.0-nano/resolve/v0.5.2/SHA256SUMS) lists hashes for the Hub files.

## License

Milk Labs licenses its contributions under [Apache 2.0](LICENSE.txt). Cohere publishes the upstream model under the same license. See [NOTICE.md](NOTICE.md) for attribution, changes and third-party materials.
