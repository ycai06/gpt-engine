import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from engine import ops
from engine.debug import Divergence, check, compare
from engine.model import GPT, Config
from engine.train import deterministic


class EngineChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(71)
        deterministic()

    @unittest.skipUnless(torch.cuda.is_available(), "GPU required")
    @torch.inference_mode()
    def test_awkward_heads_on_side_stream_and_causality(self):
        for backend in ("cuda", "reference"):
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                model = GPT(Config(width=80, heads=4, layers=2)).cuda().eval()
                ids = torch.randint(256, (2, 127), device="cuda")
                check(model, ids)
                logits = model(ids, backend=backend)
                ids[:, 41:] = (ids[:, 41:] + 1) % 256
                changed = model(ids, backend=backend)
                torch.testing.assert_close(logits[:, :41], changed[:, :41], atol=0, rtol=0)
            stream.synchronize()

    @unittest.skipUnless(torch.cuda.is_available(), "GPU required")
    @torch.inference_mode()
    def test_attention_against_double_oracle(self):
        for d in (1, 33, 64, 128):
            q, k, v = [torch.randn(2, 3, 11, d, device="cuda") for _ in range(3)]
            q *= 6
            scores = q.double() @ k.double().transpose(-2, -1) / d**0.5
            mask = torch.ones(11, 11, dtype=torch.bool, device="cuda").triu(1)
            expected = scores.masked_fill(mask, -torch.inf).softmax(-1) @ v.double()
            compare("attention", ops.attention(q, k, v), expected.float())

    def test_debugger_localizes_first_bad_layer(self):
        from unittest.mock import patch

        if not torch.cuda.is_available():
            self.skipTest("GPU required")
        model = GPT(Config(width=32, layers=1)).cuda()
        ids = torch.zeros(1, 3, dtype=torch.long, device="cuda")
        with patch("engine.ops.gelu", side_effect=lambda x: torch.zeros_like(x)):
            with self.assertRaisesRegex(Divergence, r"block.0.gelu at"):
                check(model, ids)

    def test_process_restart_matches_uninterrupted_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            uninterrupted, restarted = base / "continuous.pt", base / "resumed.pt"
            device = "cuda" if torch.cuda.is_available() else "cpu"

            def run(path, steps, *extra):
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "engine.train",
                        "--checkpoint",
                        str(path),
                        "--steps",
                        str(steps),
                        "--device",
                        device,
                        *extra,
                    ],
                    check=True,
                    capture_output=True,
                )

            run(uninterrupted, 4)
            run(restarted, 3)
            run(restarted, 4, "--resume")
            a, b = (
                torch.load(p, map_location="cpu", weights_only=True)
                for p in (uninterrupted, restarted)
            )
            for name, weight in a["weights"].items():
                self.assertTrue(torch.equal(weight, b["weights"][name]), name)
            self.assertTrue(torch.equal(a["sampler"], b["sampler"]))
            self.assertEqual(a["history"][-1], b["history"][-1])
            for key, optimizer_state in a["optimizer"]["state"].items():
                for name, tensor in optimizer_state.items():
                    self.assertTrue(torch.equal(tensor, b["optimizer"]["state"][key][name]))


if __name__ == "__main__":
    unittest.main()
