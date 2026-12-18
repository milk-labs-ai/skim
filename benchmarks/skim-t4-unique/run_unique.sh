#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_XET=1
bash setup_gpu.sh skim
g++ -O3 -ffp-contract=off -fPIC -shared place.cpp -o place.so
.venv-skim/bin/python check_dp.py
.venv-skim/bin/python -u test_unique.py | tee validation.log
.venv-skim/bin/python audit_unique.py
