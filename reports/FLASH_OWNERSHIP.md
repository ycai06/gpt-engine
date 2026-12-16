# Who writes each attention gradient?

The [offline checker](../engine/flash_ownership.py) models the launch grid, address arithmetic and causal masks in [the Triton kernels](../engine/flash.py). Across **412 concrete configurations** it checks 737,644 logical rows and 207,671,664 allowed query–key pairs in each of three traversals. Forward and query-gradient programs own query rows. Key/value-gradient programs own key rows. Each valid output row has one writer even when the last tile extends past the input.

Run both commands from the repository root with Python 3.11 or newer. They require only the standard library.

```sh
python3 -m engine.flash_ownership
python3 -m unittest discover -s tests -p test_flash_ownership.py
```

## Concrete coverage

The checker first calls [the source verifier](../engine/flash_source.py) and compares the dispatch constants and limits with the independent model. For the first 320 cases it crosses all of the following choices.

| Dimension | Cases |
|---|---|
| Batch × heads | 1 × 1 and 2 × 3 |
| Sequence length | 1, 15, 16, 17, 31, 32, 33, 63, 64, 65 |
| Width per head | 16, 32, 64, 128 |
| Storage | Three separate tensors or one packed projection |
| Input type | FP32 or BF16 |

The next 40 cases use batch two, three heads, width 32, both layouts and both types at lengths 127, 128, 129, 255, 256, 257, 511, 512, 513 and 1,024. This covers the FP32 switch to 64-row tiles at 512 and the BF16 choice of 64-row tiles at width 32. The scalar reduction uses 16-row tiles.

Another 36 cases cover the training sweep. At 4, 8 and 12 heads and lengths 256, 512 and 1,024, each trial has 2,048 total positions and width 32. All combinations use both layouts and both precisions. The final 16 cases complete the overlap with the [layout verification](../engine/layout_proof.py) examples, adding (batch, heads, length, width) tuples (2, 4, 1, 16), (2, 4, 2, 32), (1, 3, 31, 128) and (2, 5, 513, 32).

For every program, the checker compares physical addresses against flattened logical tensor coordinates. Each row of width D corresponds to D consecutive channels. Separate gradient buffers have independent address spaces. The three packed gradients share one address space, including their projection-slice displacements. The checker marks each row as written once and checks for holes. It also checks the scalar log normalizer in head-major order and the gradient reduction in output storage order.

For query-major score tiles, each query row i has a bit set of contributing key indices. A repeated bit identifies a duplicate contribution immediately. The final set must be exactly 0 through i. This catches skipped tiles, future keys and duplicated contributions even when the total number of visits looks correct. The forward check counts contributions to stored rows only. Backward masks invalid queries before computing gradients.

## Two backward phases in one program

Packed BF16 with width 32 selects the joint backward launch in **41 of the 412 cases**. These cases account for 2,845 joint programs and 51,743,464 causal pairs per traversal. For N tiles and zero-based program tile r, each program does two jobs on the same batch, head and tile.

1. The key/value phase owns the dK and dV rows at r. It visits N − r query tiles, beginning at r. Scores have shape (key, query). The checker builds a bit set per key j and requires the exact suffix j through T − 1, excluding masked queries.
2. The query phase owns the dQ rows at r. It visits r + 1 key tiles, ending at r. Scores have shape (query, key), so the expected bit set per query is the usual prefix.

The checker requires the same owner in both phases, the key/value phase first and exactly N + 1 tile visits per program. It counts diagonal pairs once in each phase because they contribute to different gradients. Equal tile counts alone do not establish equal GPU time.

## A masked index can exceed the signed range

Consider one packed projection with eight heads, width 32 and sequence length 2,796,197. Its 2,147,479,296 elements pass the original storage bound of strictly fewer than 2,147,479,552 elements. The last 64-row tile extends to row 2,796,223. Its final head and channel yield a local element offset of **2,147,499,519**, exceeding the signed 32-bit maximum of 2,147,483,647.

The final lane is masked. This arithmetic example does not imply an out-of-bounds memory transaction was observed. The added guard rounds the length up to a multiple of 64 for every batch and head, multiplies by width and by three for packed storage, and requires at most 2³¹ padded elements. This conservative check can reject shapes whose actual offsets would fit. The tests evaluate near-limit arithmetic without allocating a large tensor.

## Fault witnesses

The [negative tests](../tests/test_flash_ownership.py) deliberately change the Python model. Representative failures include the following.

| Injected change | First observable error |
|---|---|
| Drop the second tile at length 33 | Missing log-normalizer writer for row 32 |
| Repeat the first tile | Two writers for row 0 |
| Map packed dV to the dK slice | Storage coordinate differs from the expected projection slot |
| Store the first masked tail row | Row 33 lies outside length 33 |
| Permit one future key | Query 0 receives key 1 |
| Skip or repeat the off-diagonal tile in either backward traversal | Incorrect pair set or duplicate contribution for query 32 |
| Drop, duplicate or reorder a joint phase | Missing phase, repeated pair or wrong order |
| Change the second phase’s owner or use the wrong score axes | Joint owner or axis mismatch |
| Use a prefix for transposed key/value scores at length 64 | Key 0 loses query 63 |
| Allow query 65 at length 65 in the transposed tail | Key 0 receives a masked query |

These are finite checks of the modeled schedule and address expressions. They cannot establish numeric accuracy, compiler lowering, device execution order or correctness for all possible dimensions. The separate CUDA tests exercise actual kernel outputs and gradients.
