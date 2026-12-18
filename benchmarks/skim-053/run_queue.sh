#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
bash setup_cpu.sh skim
.venv-skim/bin/python -u search.py | tee search.log
.venv-skim/bin/python -u validate_queue.py | tee validate.log
.venv-skim/bin/python -u wider.py | tee wider.log
python3 audit_queue.py
