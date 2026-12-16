# Auditing the Triton source offline

The [source verifier](../engine/flash_source.py) checks [flash.py](../engine/flash.py) as Python syntax without importing PyTorch, Triton or the candidate file. Run from the repository root with Python 3.11 or newer.

```sh
python3 -S -m engine.flash_source
python3 -S -m unittest discover -s tests -p test_flash_source.py -v
python3 -S -m engine.flash_ownership
```

The first command prints the SHA-256 of the decoded source, the launch limits and the joint backward specializations. Append a candidate file path to check a different revision. The digest identifies the input. The acceptance decision uses the syntax tree.

## What the check establishes

The verifier matches the module against a restricted template. This fixes argument order, allocations, pointer bindings, launch grids, branch conditions, loops, reductions, broadcasts and masks. It resolves the two joint backward calls including the default orientation. It permits changes to comments, formatting, docstrings and literal exception messages.

For selected address expressions, the verifier expands sums and products of positive integer coefficients and known terms into sorted monomials. It substitutes the row bases and strides for both layouts and compares coefficients. For example, distributing a multiplication across the row offset can change the digest while passing verification. Unsupported operations or changes outside these rules fail closed, including some valid refactors.

Let the batch count be b, head count H, sequence length T and width D. For batch n, head h, row r and channel d, define u = n H + h. All offsets below count elements relative to the original tensor.

| Tensor | Separate | Packed |
|---|---|---|
| Q, K, V and their gradients | `(u*T+r)*D+d` | `(((n*T+r)*3+s)*H+h)*D+d` |
| O and dO | `(u*T+r)*D+d` | `((n*T+r)*H+h)*D+d` |
| Log normalizer | `u*T+r` | `u*T+r` |
| Delta | `u*T+r` | `(n*T+r)*H+h` |

Packed unbinding on dimension 2 advances each pointer by `s*H*D` for slots 0, 1 and 2. The kernels therefore use a shared relative row base `3*n*T*H+h` and stride `3*H`. Delta reduces over channels in physical output order.

### Tail lanes and integer bounds

The public entry points require positive contiguous inputs, `b*H <= 65535` and fewer than `2**31 - 4096` elements per input. The additional guard uses `P = 64*ceil(T/64)` and `C = 3` for packed inputs or 1 for separate inputs. It requires `b*H*P*C*D <= 2**31`.

Both 32-row and 64-row tiles have `0 <= r < P`, even for masked lanes. In packed storage, `n*T+r < b*P`. In separate storage, `u*T+r < b*H*P`. Including slot, head and channel gives element offsets at most `b*H*P*C*D - 1`. Delta rounds the total row count up to a multiple of 16, bounded by `b*H*P`. The launch grid uses at most `b*H` programs on the head axis and at most `b*H*P` on the row axis. These bounds concern signed 32-bit element indexing. Masked offsets can still exceed the logical allocation, so every tail load and store needs its predicate.

### Causality and ownership

For each valid query i, the forward traversal visits keys through the end of its tile. The condition `j <= i` implies `j < T`. Invalid query rows never store. Backward additionally requires `i < T` to exclude tail queries from key and value gradients. The transposed score path broadcasts i across columns and j across rows.

Each program owns a disjoint interval of output rows for one batch and head. Query gradients scan a prefix of keys. Key and value gradients scan a suffix of queries starting at the key tile. The packed BF16 width-32 joint kernel evaluates the transposed key/value pass once and the ordinary query pass once. Other cases launch the two passes separately. The [concrete checker](FLASH_OWNERSHIP.md) independently enumerates 412 configurations, covering 737,644 rows and 207,671,664 causal pairs per traversal.

## Results and limits

The [tests](../tests/test_flash_source.py) passed offline. They rejected 94 targeted edits including swapped gradient destinations, missing writes, wrong reduction axes, shifted packed bases and reversed transposed masks. The deterministic sweep also rejected all 994 distinct single-edit source variants generated from this revision.

| Edit | Count |
|---|---:|
| Substitute a loaded name | 559 |
| Swap adjacent unequal positional arguments | 172 |
| Change a numeric or Boolean literal | 98 |
| Replace a binary operator | 83 |
| Replace a comparison | 34 |
| Reverse two subscript axes | 26 |
| Swap conditional expression arms | 13 |
| Negate a branch test | 9 |

The sweep first verifies a round trip through Python's AST printer, then changes one node at a time and restores it. Parse failures do not count as successful detections. Some changes would fail at runtime, some are mathematically equivalent, and the targeted and generated sets can overlap. These counts measure sensitivity to edits. They cannot estimate the number of kernel bugs or establish coverage of all possible errors.

The check assumes ordinary PyTorch tensor storage and documented masked-memory behavior. It does not validate compiler lowering, physical byte addresses, floating-point accuracy, autograd results or speed. To run a separate CUDA comparison on the RTX 5080 after [environment setup](../REPRODUCE.md), use the following commands. A skipped CUDA test supplies no numerical evidence.

```sh
.venv/bin/python -c 'import torch; print(torch.cuda.get_device_name())'
.venv/bin/python -m unittest discover -s tests -p test_flash.py -v
```
