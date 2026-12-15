"""Offline full-split checks with a tiny, deterministic next-token model."""

import unittest
from unittest.mock import patch

import torch

from engine.train import loss_on
from engine.validation_audit import full_split


class TableModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.tensor([[4.0, -2.0], [3.0, -1.0]], dtype=torch.float64)
        self.calls = []

    def forward(self, ids, *, backend):
        self.calls.append((self.training, torch.is_grad_enabled(), backend))
        return self.table[ids]


class ValidationAuditTests(unittest.TestCase):
    def test_split_needs_at_least_one_target(self):
        for count in (0, 1):
            with self.subTest(tokens=count):
                model = TableModel()
                with self.assertRaisesRegex(ValueError, "at least two tokens"):
                    full_split(model, torch.zeros(count, dtype=torch.long))
                self.assertEqual(model.calls, [])

    def test_exact_coverage(self):
        for count, shapes in (
            (1, [(1, 1)]),
            (37, [(1, 37)]),
            (256, [(1, 256)]),
            (257, [(1, 256), (1, 1)]),
            (8 * 256, [(8, 256)]),
            (10 * 256, [(8, 256), (2, 256)]),
            (10 * 256 + 13, [(8, 256), (2, 256), (1, 13)]),
        ):
            with self.subTest(count=count):
                model = TableModel()
                tokens = torch.randint(2, (count + 1,), generator=torch.Generator().manual_seed(4))
                with patch("engine.validation_audit.loss_on", wraps=loss_on) as evaluate:
                    result = full_split(model, tokens)
                pairs = [call.args[1] for call in evaluate.call_args_list]
                self.assertEqual(result["targets"], count)
                self.assertEqual(model.calls, [(False, False, "reference")] * len(shapes))
                for side, expected in enumerate((tokens[:-1], tokens[1:])):
                    self.assertEqual([tuple(pair[side].shape) for pair in pairs], shapes)
                    observed = torch.cat([pair[side].flatten() for pair in pairs])
                    self.assertTrue(torch.equal(observed, expected))

    def test_loss_weights_each_target_equally(self):
        # A high-loss final fragment must contribute only its own 13 targets.
        model = TableModel()
        tokens = torch.cat(
            [
                torch.zeros(1 + 8 * 256, dtype=torch.long),
                torch.arange(2 * 256) % 2,
                torch.ones(13, dtype=torch.long),
            ]
        )
        result = full_split(model, tokens)
        per_target = -model.table.log_softmax(-1)[tokens[:-1], tokens[1:]]
        self.assertAlmostEqual(result["loss"], per_target.mean().item(), places=12)
