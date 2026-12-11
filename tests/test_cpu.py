import unittest

import torch

from engine.model import GPT, Config
from engine.train import loss_on


class CPUChecks(unittest.TestCase):
    def test_one_step_and_causal_mask(self):
        torch.manual_seed(32)
        model = GPT(Config(width=16, heads=2, layers=1, context=8))
        tokens = torch.randint(256, (2, 9))
        before = model(tokens[:, :-1])
        self.assertEqual(before.shape, (2, 8, 256))
        altered = tokens.clone()
        altered[:, 4:] = (altered[:, 4:] + 1) % 256
        torch.testing.assert_close(before[:, :4], model(altered[:, :-1])[:, :4], rtol=0, atol=0)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        pair = (tokens[:, :-1], tokens[:, 1:])
        loss = loss_on(model, pair)
        loss.backward()
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        opt.step()
        self.assertLess(loss_on(model, pair).item(), loss.item())
