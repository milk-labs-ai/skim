#!/bin/sh
# Minimal CUDA 12.8 toolkit (nvcc, cudart headers, cccl) and CUTLASS headers in /tmp/cuda.
set -e
mkdir -p /tmp/cuda/dl && cd /tmp/cuda/dl
base=https://developer.download.nvidia.com/compute/cuda/redist
curl -sSfLO $base/redistrib_12.8.1.json
for pkg in cuda_nvcc cuda_cudart cuda_cccl cuda_nvrtc; do
  rel=$(python3 -c "import json;print(json.load(open('redistrib_12.8.1.json'))['$pkg']['linux-x86_64']['relative_path'])")
  curl -sSfLO $base/$rel
  tar -xf $(basename $rel)
  d=$(basename $rel .tar.xz)
  cp -r $d/* /tmp/cuda/
done
cd /tmp/cuda && git clone -q --depth 1 --branch v3.9.2 https://github.com/NVIDIA/cutlass.git cutlass || git clone -q --depth 1 https://github.com/NVIDIA/cutlass.git cutlass
/tmp/cuda/bin/nvcc --version | tail -2
ls /tmp/cuda/cutlass/include/cutlass | head -3
# glibc >= 2.41 declares sinpi/cospi with noexcept; match it so nvcc 12.8 host compiles succeed.
f=/tmp/cuda/include/crt/math_functions.h
grep -q 'sinpi(double x) noexcept' $f || sed -i -E 's/(sinpi\(double x\)|sinpif\(float x\)|cospi\(double x\)|cospif\(float x\));/\1 noexcept (true);/' $f
