import unittest

import torch

from engine.model import GPT, Config


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class FlashTests(unittest.TestCase):
    def test_tiles(self):
        from engine.flash import attention

        torch.manual_seed(42)
        for t, d in [(1, 16), (31, 128), (32, 32), (65, 64), (129, 32), (512, 32), (513, 32)]:
            with self.subTest(t=t, d=d):
                inputs = [
                    torch.randn(2, 3, t, d, device="cuda", requires_grad=True) for _ in range(3)
                ]
                q, k, v = inputs
                scores = q @ k.transpose(-2, -1) / d**0.5
                mask = torch.ones(t, t, device="cuda", dtype=torch.bool).triu(1)
                ref = scores.masked_fill(mask, -torch.inf).softmax(-1) @ v
                got = attention(*inputs)
                grad = torch.randn_like(ref.transpose(-1, -2).contiguous()).transpose(-1, -2)
                actual = torch.autograd.grad(got, inputs, grad)
                expected = torch.autograd.grad(ref, inputs, grad)
                for a, b in zip((got, *actual), (ref, *expected)):
                    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)

    def test_model(self):
        torch.manual_seed(10)
        model = GPT(Config(layers=2)).cuda()
        ids = torch.randint(256, (2, 97), device="cuda")

        def run(backend):
            logits = model(ids, backend=backend)
            grads = torch.autograd.grad(logits.square().mean(), model.parameters())
            return logits, *grads

        for a, b in zip(run("flash"), run("reference")):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-4)

    def test_graph_updates(self):
        from engine.step import TrainingStep

        torch.manual_seed(5080)
        batches = [
            (
                torch.randint(256, (2, 128), device="cuda"),
                torch.randint(256, (2, 128), device="cuda"),
            )
            for _ in range(8)
        ]

        def train(graph):
            torch.manual_seed(5081)
            model = GPT(Config(layers=1)).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True, capturable=graph)
            step = TrainingStep(model, opt, "flash", graph)
            losses = [step([pair]).clone() for pair in batches]
            return torch.stack(losses), *model.parameters()

        for a, b in zip(train(True), train(False)):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-4)

    def test_input_contract(self):
        from engine.flash import attention

        q = torch.randn(1, 2, 32, 32, device="cuda")
        for bad in (q.cpu(), q.half(), q.transpose(-1, -2), q[:, :, :-1]):
            with self.assertRaises(ValueError):
                attention(q, q, bad)
        for width in (8, 24, 48):
            bad = q.new_empty(1, 2, 32, width)
            with self.assertRaises(ValueError):
                attention(bad, bad, bad)

    def test_causal_boundary(self):
        from engine.flash import attention

        torch.manual_seed(2026)
        with torch.cuda.stream(torch.cuda.Stream()):
            q, k, v = [torch.randn(1, 2, 513, 32, device="cuda") for _ in range(3)]
            before = attention(q, k, v)
            k[:, :, 65:] *= -10
            v[:, :, 65:] += 100
            after = attention(q, k, v)
            torch.testing.assert_close(before[:, :, :65], after[:, :, :65], atol=0, rtol=0)
            self.assertFalse(torch.equal(before[:, :, 65:], after[:, :, 65:]))
