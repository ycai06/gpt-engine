#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
compiler=${NVCC:-$(command -v nvcc || true)}
if [[ ! -x "$compiler" ]]; then echo 'Set NVCC to the absolute path of a CUDA 13 nvcc compiler.' >&2; exit 1; fi
mkdir -p build
"$compiler" -ccbin /usr/bin/g++ -O2 -std=c++17 -arch="${CUDA_ARCH:-sm_120}" --shared -Xcompiler=-fPIC cuda/forward.cu cuda/backward.cu -o build/libforward.so
