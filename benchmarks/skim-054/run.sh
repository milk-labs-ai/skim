#!/bin/bash
set -euo pipefail
case "$1" in
cpu) build=cpu; threads=1; numpy=2.5.5 ;;
t4) build=cu128; threads=4; numpy=2.3.5 ;;
*) exit 2 ;;
esac
export UV_HTTP_TIMEOUT=180 UV_HTTP_RETRIES=3 HF_HUB_DOWNLOAD_TIMEOUT=90 HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
wheel=milk_asr-0.5.4-py3-none-any.whl
if ! test -f "$wheel";then
    curl -fLsS "https://github.com/milk-labs-ai/skim/releases/download/v0.5.4/$wheel" -o "$wheel"
fi
echo "f1711a3158d2cf83e7fb089b7f8a59f820676b4ebca8b13858fb7dfaaf55b545  $wheel"|sha256sum -c -
uv venv --python 3.12 ".venv-$1"
source ".venv-$1/bin/activate"
uv pip install "torch==2.11.0+$build" "torchaudio==2.11.0+$build" --index https://download.pytorch.org/whl/$build --index-strategy unsafe-best-match
uv pip install huggingface_hub==2.7.0 requests pyarrow soundfile soxr "numpy==$numpy" "$wheel"
hf download milk-labs/skim-0.5_cohere-transcribe-2.0-nano --revision 33159d7ec5284a3075a47be29774a5f22fca3b78 --include '02_r2a_w4/*' --include 'model.safetensors' --local-dir skim
python -u verify.py "$1"
