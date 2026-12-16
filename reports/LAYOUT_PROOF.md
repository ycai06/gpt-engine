# Which elements do the attention kernels access?

The [December 11 example](https://github.com/ycai06/tensor-layout-lab/blob/ec2be261e609f02112d609866519f6f7f7571eb8/examples/qkv-missing-three.json) changes one stride. With four heads of width 32, the first key starts at element 128. The next token starts 384 elements later, so its key starts at 512. Advancing by 128 instead lands at 256, the first token’s value. Both addresses fit in the allocation.

[The offline driver](../engine/layout_proof.py) checks the original correct and broken views with Tensor Layout Lab, then repeats the mutation in a model of [the Triton arithmetic](../engine/flash.py). One token hides the bug. Two tokens reveal it. The original two symbolic views allow all positive batch sizes and lengths at four heads and width 32. The driver also replays the specific point `[batch=0, head=0, token=1, channel=0]` independently of which counterexample the solver selects.

## Results and scope

The [extended run](layout-proof.json) checked **56 launch configurations** with the pinned Lab and Z3 5.4.1.0. The solver proved 1,415 obligations and refuted all 18 intended negative controls across 4,348 solver queries. All 1,433 generated evidence directories passed Lab replay. Counts include the original examples, a symbolic arithmetic bound and boundary controls. A limitation, invalid specification or unexpected solver answer fails the run.

The quick suite covers the first six shapes below. The extended suite adds the entire mixed-precision training grid. One shape belongs to both sets, giving 14 distinct shapes. Each runs in FP32 and BF16 with separate and packed storage.

| Batch | Heads | Tokens | Width per head |
|---:|---:|---:|---:|
| 2 | 4 | 1 | 16 |
| 2 | 4 | 2 | 32 |
| 1 | 3 | 31 | 128 |
| 2 | 3 | 65 | 64 |
| 2 | 5 | 513 | 32 |
| 2 | 12 | 1,024 | 32 |
| 2,048 / tokens | 4, 8, 12 | 256, 512, 1,024 | 32 |

The source check runs first. It inspects the [kernel syntax and address expressions](../engine/flash_source.py) and rejects changes outside its supported contract. The solver then checks an independently transcribed model of that contract. It quantifies over every coordinate within each listed shape. The translation from source to model is a trust boundary. The separate [concrete checker](FLASH_OWNERSHIP.md) counts visits by program and causal pair. These checks do not establish floating-point accuracy, machine-code equivalence or race freedom for arbitrary compiled kernels.

## What the solver checks

Write `g = b*H + h` for the second grid index, `r = tile*block + lane` for a row, `c` for the channel, and `s = 0,1,2` for Q, K or V. All offsets below count elements from the start of the corresponding allocation.

| Access | Separate | Packed |
|---|---|---|
| Q, K, V and their gradients | `(g*T+r)*D+c` | `(((b*T+r)*3+s)*H+h)*D+c` |
| O and its incoming gradient | `(g*T+r)*D+c` | `((b*T+r)*H+h)*D+c` |
| Log normalizer | `g*T+r` | `g*T+r` |
| Delta | `g*T+r` | `(b*T+r)*H+h` |

- **Address and tail checks.** Lab’s `lowering` compares an ideal dense tensor transformed by slicing, merging, permuting and tiling against a typed integer program. The program splits `g` using quotient and remainder and computes the local offset before applying the row mask. For a packed component the pointer already contains the slice displacement `s*H*D`. The model adds that displacement once to compare against the whole allocation. Host grid extents are checked against the tiled reference. The Delta kernel separately traverses flattened physical output rows in tiles of 16.
- **Bounds and ownership.** After matching the address maps, Lab checks live byte intervals and tests that distinct live writers have disjoint intervals. Q, K and V use two or four bytes per element, while the normalizer and Delta use four. A packed gradient has one shared allocation. The three pairwise disjointness checks exclude overlap across components. A partition check also requires exactly one writer per valid component and no writer on padding. Separate gradient buffers rely on fresh allocations. Input tensors may share storage because these kernels only read them.
- **Causal masks.** A contributing pair must satisfy `0 <= key <= query < T`. The model compares the dense triangle against the tile traversal and predicates. Forward discards padded output rows. Backward masks padded queries explicitly. The additional transposed key/value check switches the physical axes while retaining the query validity test. It covers packed BF16 at width 32. The same component ownership applies when both traversals share a program.
- **Negative controls.** Mutations include the missing factor of three, a wrong V displacement, head-major Delta, inclusive tail checks, a floor-divided launch, dropping the diagonal, masking the key instead of the query, missing or duplicate gradient writers, overlapping K/V gradients and a zero row stride. Each refutation must have the expected reason and a witness accepted by Lab’s concrete oracle. No deliberately unsafe GPU launch is needed.

## Masked lanes and the signed index limit

At `B=1, H=8, T=2796197, D=32`, the old storage check accepted 2,147,479,296 packed elements. The last padded row is 2,796,223. At head 7, the row offset multiplication alone would yield 2,147,499,488, above the signed 32-bit maximum. Lab reports a signed arithmetic fault even though the lane is masked. This is an arithmetic counterexample in the model. It does not demonstrate a physical read past the buffer.

The new guard bounds the number of elements after rounding each sequence length up to a multiple of 64. For positive group count `N`, true pitch `A` and padded pitch `P`, Lab proves that `group*A + position` stays below 2³¹ whenever `group < N`, `position < P`, both indices are nonnegative, `A <= P` and `N*P <= 2³¹`. For packed QKV the group is a batch and the pitch is `T*3*H*D`. For separate tensors the group is a batch/head pair and the pitch is `T*D`. Replacing `T` with its rounded value gives the corresponding padded pitch. The output and scalar maps require no larger span. The flattened Delta pass rounds the total row count to 16, which also fits the 64-row padding budget. This bound concerns representability. Only live lanes receive allocation-bounds guarantees.

## Reproduce offline

Use a local checkout of [Tensor Layout Lab at ec2be26](https://github.com/ycai06/tensor-layout-lab/tree/ec2be261e609f02112d609866519f6f7f7571eb8) and an interpreter with its pinned `z3-solver==5.4.1.0` installed. Python 3.14 was used here. The verifier checks the pinned manifest digest and file hashes for Lab modules and QKV examples. It does not fetch code or require CUDA, Triton, PyTorch, or corpus data.

For a pinned checkout or exported tree, run [the offline check](../scripts/check-layout.sh) from the GPT Engine root. `PYTHON` defaults to `python3`.

```sh
LAB_ROOT=build/layoutlab-pin PYTHON="$(cd ../tensor-layout-lab && pwd)/.venv/bin/python" scripts/check-layout.sh
```

This runs the source, ownership and solver tests, generates and replays extended evidence in a temporary directory, and checks counts, digests and counterexamples against [the published results](layout-proof.json). To create a clean snapshot from a sibling repository and retain the individual solver files for inspection, use the following commands.

```sh
set -e
lab=$(cd ../tensor-layout-lab && pwd)
py="$lab/.venv/bin/python"
pin=ec2be261e609f02112d609866519f6f7f7571eb8
mkdir -p build
work=$(mktemp -d "$PWD/build/layout.XXXXXX")
git -C "$lab" archive "$pin" | tar -xf - -C "$work"
export PYTHONPATH="$work"
"$py" -m unittest discover -s tests -p test_layout_proof.py
PYTHONHASHSEED=12 "$py" -m engine.layout_proof --extended --output "$work/results.json" --evidence "$work/queries"
PYTHONHASHSEED=91 "$py" -m engine.layout_proof --extended --replay "$work/queries" --output "$work/replay.json"
"$py" -m layoutlab.replay "$work/queries/missing-three-t2"
```

Alternatively point `PYTHONPATH` directly at the pinned checkout. Omit `--extended` to run the 24 quick configurations. Each solver query defaults to a five-second timeout. `--evidence` requires a fresh path and saves the specifications, solver inputs, answers and witnesses. The replay command checks the exact expected specifications, calls Lab’s replay for every obligation, requires a definitive answer and rejects extra directories. The extended replay adds `"replayed": 1433` to the summary. The last command checks a single negative control independently.

**Replay isolation.** Reusing a Z3 context across hundreds of obligations produced a sporadic `Stored query differs from regenerated byte_unique` error in Lab. The same evidence passed in a fresh interpreter. Lab simplifies addresses before serializing SMT, and differences in the generated expressions can survive its query normalization. We now give each generation and replay call a fresh context. The CLI temporarily switches the pinned Z3Py implementation’s private `_main_ctx` and restores it on exit because Lab uses implicit contexts throughout. Run this single-threaded driver in its own process. A loop calling raw Lab replay in one shared context bypasses that isolation. Both full commands above use unchanged Lab signature and witness checks with different Python hash seeds.

Solver witnesses need not be unique. Compare the source and specification digests, counts and replay outcomes when reproducing results. The [RTX 5080 study](JOINT.md) tests native execution separately from these offline obligations.

### Replay the archived solver inputs

The [recorded queries](layout-replay.tar.gz) include each specification, solver input and result. To replay these exact files with the pinned checkout and solver environment from [REPRODUCE.md](../REPRODUCE.md#solver-replay), run from the repository root.

```sh
work=$(mktemp -d)
tar -xzf reports/layout-replay.tar.gz -C "$work"
PYTHONPATH="$PWD/build/layoutlab-pin" PYTHONHASHSEED=91 build/solver/bin/python -m engine.layout_proof --extended --replay "$work" --output "$work.json"
```

The output should include 1,433 replays. The CI script also generates an independent set from source and checks the published counterexamples.
