"""Opt in with RUN_LONG_CUDA=1 on a CUDA machine with Triton installed."""

import copy
import os
import unittest

import torch

from engine.model import Config, GPT
from engine.step import TrainingStep


@unittest.skipUnless(os.environ.get("RUN_LONG_CUDA") == "1", "Set RUN_LONG_CUDA=1 to run")
class LongGraphTests(unittest.TestCase):
    def train(self, initial, windows, backend, graph):
        model = copy.deepcopy(initial).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True, capturable=graph)
        update = TrainingStep(model, optimizer, backend, graph)
        losses = []
        for window in windows:
            # Mirror engine.data.batch's overlapping next-token views. Replay
            # reuses the same output address, so save the loss before the next step.
            pair = (window[:, :-1], window[:, 1:])
            losses.append(update([pair]).clone())

        self.assertEqual(update.graph is not None, graph)
        counts = torch.stack([optimizer.state[p]["step"] for p in model.parameters()])
        self.assertEqual(counts.tolist(), [len(windows)] * len(counts))
        return torch.stack(losses).cpu(), model.cpu().state_dict()

    def test_long_graph_updates_match_eager(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        self.addCleanup(setattr, torch.backends.cuda.matmul, "allow_tf32", previous_tf32)
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(5080)
            initial = GPT(Config(width=128, heads=4, layers=4, context=4096))
        for batch, length in [(4, 1024), (2, 2048), (1, 4096)]:
            # Three warmups, first replay, then four replays with new inputs.
            rng = torch.Generator().manual_seed(5081)
            windows = torch.randint(256, (8, batch, length + 1), generator=rng).cuda()
            for backend in ("flash", "sdpa"):
                with self.subTest(backend=backend, batch=batch, length=length):
                    eager = self.train(initial, windows, backend, graph=False)
                    replay = self.train(initial, windows, backend, graph=True)
                    torch.testing.assert_close(replay, eager, atol=2e-6, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
