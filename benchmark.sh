#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python=${PYTHON:-.venv/bin/python}
if [[ -d build/headers/usr/include/python3.14 ]]; then
    export CPATH="$PWD/build/headers/usr/include/python3.14:$PWD/build/headers/usr/include${CPATH:+:$CPATH}"
fi
export TORCHINDUCTOR_COMPILE_THREADS=2
out=${1:-runs/benchmark}
if [[ -e "$out" ]]; then echo "Choose a new benchmark output directory." >&2; exit 1; fi
mkdir -p "$out"
for mode in cuda cuda-cached reference compiled; do
    for variant in standard fused graph; do
        flags=()
        if [[ "$variant" != standard ]]; then flags+=(--fused-adamw); fi
        if [[ "$variant" == graph ]]; then flags+=(--cuda-graph); fi
        "$python" -m engine.bench "$mode" "${flags[@]}" --output "$out/$mode-$variant.json"
    done
done
