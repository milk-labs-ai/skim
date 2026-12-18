#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
case "$1" in
  cpu)
    bash setup_cpu.sh skim
    .venv-skim/bin/python -u paired_cpu.py | tee cpu.log ;;
  t4)
    bash setup_gpu.sh skim
    g++ -O3 -ffp-contract=off -fPIC -shared place.cpp -o place.so
    .venv-skim/bin/python -u paired_gpu.py | tee t4.log ;;
  *) exit 2 ;;
esac
