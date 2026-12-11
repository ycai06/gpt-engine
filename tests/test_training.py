import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import copy
import tempfile
import unittest
from pathlib import Path

import torch

from engine.gradcheck import check_model, numerical_checks
from engine.model import GPT, Config
from engine.step import TrainingStep
from engine.train import deterministic, train


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TrainingChecks(unittest.TestCase):
    def setUp(self):
        deterministic()
        torch.manual_seed(45)
        self.cfg = Config(width=40, heads=2, layers=1, context=17)

    def test_gradients_and_numerical_derivatives(self):
        numerical_checks()
        for backend in ("cuda", "cuda-cached"):
            check_model(GPT(self.cfg).cuda(), 2, 17, backend)

    def test_accumulation_matches_full_batch(self):
        a = GPT(self.cfg).cuda()
        b = copy.deepcopy(a)
        x = torch.randint(256, (4, 17), device="cuda")
        y = torch.randint_like(x, 256)
        for net, pairs in [(a, [(x, y)]), (b, list(zip(x.chunk(2), y.chunk(2))))]:
            TrainingStep(net, torch.optim.SGD(net.parameters(), lr=0), "cuda")(pairs)
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=2e-5, atol=2e-5)

    def test_graph_resume_and_eager_equivalence(self):
        with tempfile.TemporaryDirectory() as tmp:

            def execute(name, steps, graph, resume=False):
                path = Path(tmp) / name
                train(
                    path,
                    steps,
                    resume,
                    cfg=self.cfg,
                    size=2,
                    length=17,
                    accumulation=2,
                    backend="cuda",
                    fused=True,
                    graph=graph,
                )
                return torch.load(path, map_location="cpu", weights_only=True)

            a = execute("graph", 9, True)
            execute("restart", 4, True)
            b = execute("restart", 9, True, True)
            e = execute("eager", 9, False)
            for other in (b, e):
                self.assertEqual(a["history"][-1], other["history"][-1])
                for name in a["weights"]:
                    torch.testing.assert_close(
                        a["weights"][name], other["weights"][name], atol=0, rtol=0
                    )
                for k, state in a["optimizer"]["state"].items():
                    for field, v in state.items():
                        self.assertTrue(torch.equal(v, other["optimizer"]["state"][k][field]))
