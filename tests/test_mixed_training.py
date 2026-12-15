"""Exercise mixed-precision training with generated data and disposable checkpoints."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from engine.model import GPT, Config
from engine.step import TrainingStep, check_bf16
from engine.train import train


class MixedTrainingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "weights.pt"
        self.cfg = Config(width=32, heads=1, layers=1, context=17)
        tokens = torch.arange(512).remainder(256).byte()
        corpus = patch("engine.train.corpus", return_value=(tokens, tokens.flip(0)))
        self.corpus = corpus.start()
        self.addCleanup(corpus.stop)
        self.addCleanup(
            torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled()
        )

    def read(self):
        return torch.load(self.path, map_location="cpu", weights_only=True)

    def test_reject_unsupported_precision_before_training(self):
        with self.assertRaisesRegex(ValueError, "BF16"):
            train(self.path, 1, device=torch.device("cpu"), bf16=True)
        model = GPT(self.cfg)
        with self.assertRaisesRegex(ValueError, "BF16"):
            TrainingStep(model, torch.optim.SGD(model.parameters(), lr=0), "sdpa", bf16=True)
        for backend in ("cuda", "cuda-cached"):
            with self.assertRaisesRegex(ValueError, "BF16"):
                train(self.path, 1, backend=backend, bf16=True)
        self.assertFalse(self.path.exists())
        self.corpus.assert_not_called()

    def test_native_flash_capability_on_selected_device(self):
        device = torch.device("cuda:1")
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.device") as select,
            patch("torch.cuda.is_bf16_supported", return_value=False) as supports,
        ):
            with self.assertRaisesRegex(ValueError, "BF16"):
                check_bf16("flash-packed", device)
            select.assert_called_once_with(device)
            supports.assert_called_once_with(including_emulation=False)

    def test_resume_legacy_precision_and_reject_overrides(self):
        train(self.path, 1, device="cpu", cfg=self.cfg, size=2, length=17, backend="sdpa-packed")
        state = self.read()
        self.assertIs(state.pop("bf16"), False)
        torch.save(state, self.path)
        train(self.path, 2, resume=True, device=torch.device("cpu"))
        state = self.read()
        self.assertIs(state["bf16"], False)
        self.assertEqual(state["backend"], "sdpa-packed")
        self.assertEqual(state["step"], 2)
        for saved, requested in ((False, True), (True, False), ("false", None)):
            state["bf16"] = saved
            torch.save(state, self.path)
            with self.assertRaisesRegex(ValueError, "precision"):
                train(self.path, 3, resume=True, device="cpu", bf16=requested)
            self.assertEqual(self.read()["step"], 2)

    def test_bf16_graph_resume_and_optimizer_state(self):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            self.skipTest("Native CUDA BF16 required")
        settings = {
            "cfg": self.cfg,
            "size": 2,
            "length": 17,
            "accumulation": 2,
            "backend": "flash-packed",
            "fused": True,
            "graph": True,
            "bf16": True,
        }
        train(self.path, 9, **settings)
        expected = self.read()
        self.path = self.path.with_name("resumed.pt")
        train(self.path, 4, **settings)
        train(self.path, 9, resume=True)
        actual = self.read()
        self.assertIs(actual["bf16"], True)
        self.assertEqual(actual["history"][-1], expected["history"][-1])
        for a, b in zip(actual["history"], expected["history"], strict=True):
            self.assertEqual(a["train_loss"], b["train_loss"])
        torch.testing.assert_close(actual["weights"], expected["weights"], rtol=0, atol=0)
        torch.testing.assert_close(
            actual["optimizer"]["state"], expected["optimizer"]["state"], rtol=0, atol=0
        )
        self.assertTrue(torch.equal(actual["sampler"], expected["sampler"]))
        self.assertTrue(all(t.dtype == torch.float32 for t in actual["weights"].values()))
        for state in actual["optimizer"]["state"].values():
            self.assertEqual(state["exp_avg"].dtype, torch.float32)
            self.assertEqual(state["exp_avg_sq"].dtype, torch.float32)

    def test_autocast_is_scoped_to_forward(self):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            self.skipTest("Native CUDA BF16 required")
        model = GPT(self.cfg).cuda()
        opt = torch.optim.AdamW(model.parameters())
        dtypes = []
        handle = model.blocks[0].qkv.register_forward_hook(
            lambda module, inputs, output: dtypes.append(output.dtype)
        )
        self.addCleanup(handle.remove)
        tokens = torch.randint(256, (2, 17), device="cuda")
        step = TrainingStep(model, opt, "sdpa-packed", bf16=True)
        loss = step([(tokens, tokens)])
        self.assertEqual(loss.dtype, torch.float32)
        self.assertFalse(torch.is_autocast_enabled("cuda"))
        with torch.no_grad():
            model(tokens, backend="sdpa-packed")
        self.assertEqual(dtypes, [torch.bfloat16, torch.float32])
