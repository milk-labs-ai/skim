#!/usr/bin/env bash
set -euo pipefail
[[ "${1:-}" == skim ]] || { echo "Pass skim as the argument"; exit 1; }
ver=2.11.0
uv venv --python 3.12 ".venv-$1"
source ".venv-$1/bin/activate"
uv pip install "torch==$ver+cpu" "torchaudio==$ver+cpu" --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
uv pip install huggingface_hub==2.7.0 requests pyarrow==26.0.1 soundfile soxr numpy==2.5.5
hf download milk-labs/skim-0.5_cohere-transcribe-2.0-nano --revision 33159d7ec5284a3075a47be29774a5f22fca3b78 --include '02_r2a_w4/*' --include 'model.safetensors' --include 'releases/milk_asr-0.5.3-py3-none-any.whl' --local-dir skim
echo '050e427fa449afd5f57c4e10bc4f64e69848e49be5287085c1b53cd9d25034ed  skim/releases/milk_asr-0.5.3-py3-none-any.whl' | sha256sum -c -
uv pip install skim/releases/milk_asr-0.5.3-py3-none-any.whl
