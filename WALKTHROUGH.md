# From four bytes to a training step

Start with the [CPU demo](engine/walkthrough.py). It uses the same model class as the benchmark with a smaller configuration. With PyTorch installed, run the following from the repository root.

```sh
python3 -m engine.walkthrough
```

## 1. Make a prediction problem

The bytes for KING are 75, 73, 78 and 71. Slice the same sequence in two ways. Inputs drop the last byte and targets drop the first.

| Visible prefix | Next byte |
|---|---|
| K | I |
| KI | N |
| KIN | G |

The three positions form one row of a tensor, a multidimensional array. A causal mask prevents early positions from reading future bytes while the GPU computes all positions together. Try changing G. The input remains identical and only the last target changes.

## 2. Read the forward pass

Open [GPT.forward](engine/model.py). The model adds a learned vector for the byte to one for its position. Each block uses attention to combine earlier information and a small feed-forward network to transform it. Residual additions preserve a direct path through the block.

The demo returns a tensor shaped `[1, 3, 256]`. Each of the three positions gets a score for each possible byte. These scores are called logits. The larger study uses four blocks, four attention heads, width 128 and sequences of 128 bytes.

## 3. Turn scores into loss

Cross-entropy takes the negative natural logarithm of the probability assigned to each correct target and averages the results. Uniform predictions give about 5.55 nats per byte. A randomly initialized model can do worse. The demo starts near 6.024 with the recorded seed.

## 4. Change the weights

The [update loop](engine/step.py) clears old gradients. Backpropagation differentiates the loss with respect to the weights. AdamW uses those gradients and running statistics to update the parameters. On the recorded CPU run, loss on the same example fell to about 5.974 after one update. This is a wiring check. A model can memorize a short sequence.

## 5. Test on different text

The [data loader](engine/data.py) verifies the book's checksum, strips the wrapper, and reserves its final tenth for validation before sampling windows. Each training target is one byte. The precision study evaluates 16 fixed batches without updating weights. A lower validation loss means the correct bytes received higher geometric mean probability.

## 6. Decide what to optimize

Read the [time-to-loss study](reports/TIME_TO_LOSS.md). For the first seed, look at the last recorded validation check for each batch size. Multiply updates by batch size and by 128 to count targets. Then compare elapsed time. The larger batch needed fewer steps but more targets. Why would a benchmark that preloads every input tell a different story?

## 7. Trace a failure

The [debugger](engine/debug.py) compares intermediate activations with the PyTorch reference. The [regression test](tests/test_engine.py) deliberately substitutes zeros for GELU and checks that the first mismatch is reported in the right layer. The [gradient checks](engine/gradcheck.py) test the backward pass separately. Matching predictions alone would miss an incorrect gradient.

A useful next experiment is to change only the learning rate for the large batch. Choose it on separate calibration runs, freeze the rule and evaluate on new seeds. Keep the failed trials in the table.
