#!/bin/sh
# Hugging Face t4-small sandbox setup used for the numbers in README.md: Python env, Skim (editable), pinned model
# files, the skim-054 benchmark parquet and the LibriSpeech test parquets. Then run setup_cuda.sh.
set -e
W=${W:-/tmp/w}
mkdir -p $W && cd $W
python3 -m venv venv
venv/bin/pip install -q --upgrade pip
venv/bin/pip install -q torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
venv/bin/pip install -q transformers==5.27.0 "numpy>=2.0,<3" soundfile==0.14.0 soxr==0.5.0 "safetensors>=0.6" \
  "huggingface-hub>=1.0,<3" zstandard==0.26.0 pyarrow requests
[ -d skim ] || git clone -q https://github.com/milk-labs-ai/skim.git skim
venv/bin/pip install -q --no-deps -e skim
venv/bin/hf download milk-labs/skim-0.5_cohere-transcribe-2.0-nano --revision 6f242d9195f7e14e3279a11253cd0f0768a38a0b \
  --include '02_r2a_w4/**' --include 'model.safetensors' --local-dir $W/model
cd $W/skim/benchmarks/skim-054 && $W/venv/bin/python -c "from unique import queue; queue()"
mkdir -p $W/skim/benchmarks/t4-fast/ls && cd $W/skim/benchmarks/t4-fast/ls
ln -sf ../../skim-054/test-clean.parquet test-clean.parquet
curl -sSfL -o test-other.parquet \
  https://huggingface.co/datasets/openslr/librispeech_asr/resolve/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/other/test/0000.parquet
cd $W && venv/bin/python -c "import torch, triton; print(torch.__version__, torch.version.cuda, triton.__version__, torch.cuda.get_device_name())"
echo SETUP_DONE
