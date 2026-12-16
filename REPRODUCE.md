# Reproducing the experiments

## Joint backward and Tensor Layout Lab

Run from a full Git checkout. The [study](reports/JOINT.md) distinguishes training, graph replay, numerical controls and the offline proofs. To inspect the released evidence without a GPU or third-party packages, use Python 3.12 or 3.14.

```sh
(cd reports && sha256sum -c SHA256SUMS)
python3 -S -m engine.flash_source
python3 -S -m engine.flash_ownership
python3 -S -m engine.verify_attention
python3 -S -m engine.verify_joint
python3 -S -m engine.joint_uncertainty
python3 -S -m engine.joint_report reports/joint-main.jsonl --expected-seeds 24
for suite in flash_source flash_ownership joint_report joint_evidence joint_uncertainty verify_attention; do
    python3 -S -m unittest discover -s tests -p "test_$suite.py" || exit 1
done
```

### Solver replay

Fetch the [December 11 revision](https://github.com/ycai06/tensor-layout-lab/tree/ec2be261e609f02112d609866519f6f7f7571eb8) and set up a separate environment once. Existing installations can skip the downloads. The last command runs offline, regenerates and replays the obligations and checks the published witnesses. See [proof details](reports/LAYOUT_PROOF.md) to retain individual SMT queries.

```sh
mkdir -p build
lab="$PWD/build/layoutlab-pin"
git clone https://github.com/ycai06/tensor-layout-lab.git "$lab"
git -C "$lab" checkout --detach ec2be261e609f02112d609866519f6f7f7571eb8
python3.14 -m venv build/solver
build/solver/bin/python -m pip install -r "$lab/requirements.txt"
LAB_ROOT="$lab" PYTHON=build/solver/bin/python scripts/check-layout.sh
```

### RTX 5080 replay

Use the CUDA environment below with matching Python development headers, Triton 3.6.0 and nvidia-smi. If the headers live outside the compiler search path, add their directories to CPATH. The system used Python 3.14 and PyTorch 2.11.0+cu130. Run serially with a fresh directory. The timing runners create files exclusively. The legacy kernel and original graph warmup are loaded by digest from Git revision 02afaf2. A shallow checkout must fetch that commit first.

```sh
py=.venv/bin/python
mkdir -p runs
out=$(mktemp -d "$PWD/runs/replay.XXXXXX")
nvidia-smi
"$py" "$lab/research/attention_gradients.py" --device cpu
"$py" "$lab/research/attention_gradients.py" --device cuda
"$py" -m engine.stride_replay --device cpu > "$out/stride-cpu.json"
"$py" -m engine.stride_replay --device cuda > "$out/stride-gpu.json"
"$py" -m unittest discover -s tests -p test_flash.py -v
"$py" -m unittest discover -s tests -p test_joint_cuda.py -v
"$py" -m engine.launch_sweep "$out/launch-sweep.jsonl" --seed 7100 --rounds 21
"$py" -m engine.attention_race "$out/attention-race.jsonl" --seed 7300 --rounds 101
"$py" -m engine.attention_race "$out/attention-tails.jsonl" --seed 7350 --rounds 101 --tails
```

The training commands use the pinned corpus described below. Allow several hours. The minute limits stop collection at chunk boundaries and do not guarantee completion. Add `--resume` to the first command for an incomplete clean prefix. Keep the same study settings. Use a new output file to retry the follow-up. Its first phase depends on the measured loss gaps, so a local run can have a different number of trials.

```sh
"$py" -m engine.joint_study "$out/joint-main.jsonl" --start 7400 --seeds 24 --steps 12000 --minutes 550
python3 -S -m engine.joint_report "$out/joint-main.jsonl" --expected-seeds 24
CUBLAS_WORKSPACE_CONFIG=:4096:8 "$py" -m engine.joint_followup "$out/joint-followup.jsonl" --input "$out/joint-main.jsonl" --minutes 180
python3 -S -c 'import sys; from engine.verify_joint import check; check(*sys.argv[1:])' "$out/joint-main.jsonl" "$out/joint-followup.jsonl"
"$py" -m engine.joint_study "$out/joint-current.jsonl" --current-step --start 7400 --seeds 1 --minutes 35
python3 -S -m engine.joint_report "$out/joint-current.jsonl" --expected-seeds 1
"$py" -m engine.joint_study "$out/joint-7402.jsonl" --current-step --start 7402 --seeds 1 --minutes 27
python3 -S -m engine.joint_report "$out/joint-7402.jsonl" --expected-seeds 1
```

## CPU demo and checks

Use Python 3.12 or 3.14. The demo and its CPU test use synthetic data. The training CLI fetches [a pinned GITenberg snapshot](https://github.com/GITenberg/The-Complete-Works-of-William-Shakespeare_100/blob/c6728ea4a6edd5f1bfabd31324dbd509b2c6f29a/100-0.txt) on first use and checks the SHA-256 in [data.py](engine/data.py). A local copy belongs at `data/100-0.txt`.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m engine.walkthrough
.venv/bin/python -m unittest discover -s tests -p test_cpu.py
.venv/bin/python -m engine.train --device cpu --steps 4 --checkpoint runs/cpu.pt
.venv/bin/python -m engine.train --device cpu --steps 8 --resume --checkpoint runs/cpu.pt
```

Resume takes a total number of updates. Checkpoints store weights, optimizer, sampler, training history, model configuration and corpus fingerprint. Choose fresh paths for independent runs. The reference model has no dropout. Exact resume checks apply on the same device and software stack.

## Rebuild and test CUDA

The measurements used Linux x86-64, an RTX 5080 and PyTorch 2.11.0+cu130. Use a fresh GPU environment in place of the CPU environment above. A CUDA 13 toolkit, compatible driver and g++ are required for the custom kernels. Set NVCC if nvcc is outside PATH and CUDA_ARCH for other architectures. The default is sm_120. Other devices are unverified.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.11.0+cu130 --index-url https://download.pytorch.org/whl/cu130
./build.sh
.venv/bin/python -m unittest discover -s tests -v
```

For a small first check, train a 500-step reference, then run the layer and gradient comparisons.

```sh
.venv/bin/python -m engine.train --steps 500 --checkpoint runs/reference.pt
.venv/bin/python -m engine.debug --checkpoint runs/reference.pt --json runs/parity.json
.venv/bin/python -m engine.gradcheck --checkpoint runs/reference.pt --json runs/gradients.json
```

The [original log](reports/training.jsonl) ended at 2.49268 validation loss. See [layer comparisons](reports/parity.json) and [gradient evidence](reports/gradients.json). This pilot used one microbatch per update. The subsequent comparison used two.

## Matched trajectories

```sh
.venv/bin/python -m engine.train --steps 1000 --accumulation 2 --checkpoint runs/reference-1000.pt
.venv/bin/python -m engine.train --backend cuda --steps 1000 --accumulation 2 --checkpoint runs/cuda-1000.pt
.venv/bin/python -m engine.train --backend cuda-cached --fused-adamw --cuda-graph --steps 1000 --accumulation 2 --checkpoint runs/optimized-1000.pt
```

The streamed forward kernel keeps a running softmax per query. Its backward pass reconstructs quadratic probabilities. Cached attention saves probabilities instead. The custom operations support first-order gradients and FP32. The streamed kernel supports head width up to 128. Graph replay requires fixed shapes and fused AdamW. The first three warmup updates count toward training.

## Benchmarking

```sh
./benchmark.sh runs/new-benchmark
.venv/bin/python -m engine.bench cuda --profile --output runs/one-profile.json
```

The compiled backend also needs matching Python development headers. The benchmark script launches one process per configuration. See the [timing report](reports/TRAINING.md) for measurement boundaries. To recreate the original report from new checkpoints, use a disposable checkout. The historical `engine.accuracy` and `engine.results` scripts write into tracked reports. The latter expects the three matching checkpoints above, matplotlib, `reports/bench-accuracy.json` and twelve files in `reports/benchmark/`. Use `python3 -m engine.verify` to check the shipped data without changing those files.

## Precision and time to target

See the [batch and precision protocol](reports/PRECISION.md) and [time to loss](reports/TIME_TO_LOSS.md). These run the PyTorch reference path without the custom shared library. Each collector refuses to overwrite its output. The timing comparison uses a different validation sample count from the original trajectory study.

## Tiled causal attention on the RTX 5080

The [FlashAttention study](reports/FLASH.md#scope-and-reproduction) includes the profiling, tile search, isolated memory and matched training commands. Use the existing CUDA PyTorch environment with Triton 3.6.0 and matching Python headers. If the headers were extracted into the local build directory, this checkout used the following include paths.

```sh
export CPATH="$PWD/build/headers/usr/include/python3.14:$PWD/build/headers/usr/include${CPATH:+:$CPATH}"
.venv/bin/python -m unittest discover -s tests -p test_flash.py
.venv/bin/python -m engine.train --backend flash --fused-adamw --cuda-graph --steps 50 --checkpoint runs/example-flash.pt
.venv/bin/python -m engine.train --resume --steps 100 --checkpoint runs/example-flash.pt
```

On the study machine, the resumed 100-step run matched an uninterrupted run exactly for all logged losses and model weights. Use a fresh checkpoint path for each new experiment. The flash backend compiles on first use. The original shared library is only needed for the older CUDA backends and their tests.

For complete training at 1,024–4,096 positions, use the [guarded RTX 5080 commands and paired reporter](reports/FLASH-LONG.md#rtx-5080-commands).

## BF16 and packed projections

The [precision, layout and full-validation report](reports/MIXED.md#reproduction) includes the commands and measurement boundaries for both sweeps. Run `python3 -m engine.verify_mixed` to check the logs offline. For a short training example on CUDA with native BF16 support, use a fresh checkpoint path.

```sh
.venv/bin/python -m engine.train --backend flash-packed --bf16 --fused-adamw --cuda-graph --steps 25 --checkpoint runs/bf16-example.pt
.venv/bin/python -m engine.train --resume --steps 50 --checkpoint runs/bf16-example.pt
```

Resume inherits the saved precision. Older checkpoints default to FP32. An explicit change between `--bf16` and `--no-bf16` is rejected during resume. For PyTorch's strided attention path, start a separate run with `--backend sdpa-packed`. The original hand-written CUDA backends support FP32 only.

The 1,000-step BF16 checkpoint check used the default GPT configuration, fused AdamW and CUDA graph replay. For each of `flash-packed` and `sdpa-packed`, a run resumed from step 100 matched its own uninterrupted run in all 53 parameter tensors, sampler state and logged loss history on the RTX 5080.
