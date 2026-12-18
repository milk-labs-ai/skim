#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
  skim) ver=2.11.0 ;;
  one) ver=2.10.0 ;;
  *) echo "Usage: bash setup.sh skim|one"; exit 1 ;;
esac
uv venv --python 3.12 ".venv-$1"
source ".venv-$1/bin/activate"
uv pip install "torch==$ver+cu128" "torchaudio==$ver+cu128" --index https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
uv pip install huggingface_hub==2.7.0 requests pyarrow soundfile soxr numpy==2.3.5
if [[ "$1" == skim ]]; then
  hf download milk-labs/skim-0.5_cohere-transcribe-2.0-nano --revision 33159d7ec5284a3075a47be29774a5f22fca3b78 --include '02_r2a_w4/*' --include 'model.safetensors' --include 'releases/milk_asr-0.5.3-py3-none-any.whl' --local-dir skim
  echo '050e427fa449afd5f57c4e10bc4f64e69848e49be5287085c1b53cd9d25034ed  skim/releases/milk_asr-0.5.3-py3-none-any.whl' | sha256sum -c -
  uv pip install skim/releases/milk_asr-0.5.3-py3-none-any.whl
else
  hf download milk-labs/one-percent_cohere-transcribe-2.0 --revision 5264c6ebb4b96401f6b918cfa4546b2a88e4648d --exclude mini-w4.mini --local-dir one
  (cd one && sha256sum --check --ignore-missing SHA256SUMS)
  uv pip install -r one/requirements.txt
  python prepare_one.py one
fi

