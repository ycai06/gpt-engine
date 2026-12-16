import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from engine import layout_proof as proof


class SpecificationTests(unittest.TestCase):
    def test_suite_covers_study_and_dispatch(self):
        self.assertEqual(len(set(proof.STUDY)), 9)
        self.assertTrue(all(b * t == 2048 and d == 32 for b, _, t, d in proof.STUDY))
        for t, dtype, tile in ((511, False, 32), (512, False, 64), (2, True, 64)):
            s = proof.Case(2, 4, t, 32, True, dtype)
            self.assertEqual(s.block, tile)
            self.assertEqual("causal-kv-transposed" in dict(proof.obligations(s)), dtype)
            checks = dict(proof.obligations(s))
            self.assertEqual(checks["delta-input-address"]["layout"]["shape"], [8 * t, 32])
            self.assertEqual(checks["delta-address"]["layout"]["shape"], [2, t, 4])
            self.assertEqual(checks["lse-address"]["layout"]["shape"], [2, 4, t])
            self.assertEqual(checks["delta-store-owners"]["access"]["element_bytes"], 4)
            pair = checks["kv-disjoint"]
            self.assertEqual(pair["left"]["view"]["storage"], pair["right"]["view"]["storage"])
            self.assertEqual(pair["right"]["element_bytes"], 2 if dtype else 4)

    def test_separate_allocations(self):
        s = proof.Case(2, 3, 65, 64, False, True)
        checks = dict(proof.obligations(s))
        self.assertEqual(
            {checks[f"{field}-owners"]["access"]["view"]["storage"] for field in "qkv"}, set("qkv")
        )
        self.assertNotIn("gradient-partition", checks)


@unittest.skipUnless(
    find_spec("layoutlab") and find_spec("z3"), "requires pinned Tensor Layout Lab and Z3"
)
class LabTests(unittest.TestCase):
    def test_solver_and_replay(self):
        from layoutlab.replay import replay

        with tempfile.TemporaryDirectory() as tmp:
            evidence = Path(tmp) / "proofs"
            result = proof.run(evidence=evidence)
            self.assertEqual(result["cases"], 24)
            self.assertEqual(result["proved"], 607)
            self.assertEqual(result["refuted"], 18)
            self.assertEqual(
                result["dec11"], {"index_bhtd": [0, 0, 1, 0], "expected": 512, "actual": 256}
            )
            for name in (
                "qkv-missing-three",
                "old-guard",
                "missing-three-t2",
                "wrong-v-pointer",
                "head-major-delta",
                "floor-grid",
                "missing-diagonal",
                "mask-key-not-query",
                "missing-dv",
                "duplicate-dk",
                "dv-overlaps-dk",
                "dq-zero-time-stride",
            ):
                with self.subTest(name=name):
                    self.assertTrue(replay(evidence / name)["witness_replayed"])
            self.assertEqual(replay(evidence / "missing-three-t1")["current_status"], "proved")
            for field in ("q", "out", "lse", "delta", "delta-input", "delta-store"):
                witness = result["negative_controls"][f"tail-{field}"]["witness"]
                self.assertIsNone(witness["expected"])
                self.assertIsNotNone(witness["actual"])

    def test_replay_isolation_and_tamper_detection(self):
        import z3
        from layoutlab.evidence import save
        from layoutlab.verify import verify

        s = proof.Case(8, 8, 256, 32, True, False)
        spec = dict(proof.obligations(s))["v-owners"]
        original = z3.main_ctx()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v-owners"
            with proof._isolated_solver():
                self.assertIsNot(z3.main_ctx(), original)
                save(path, spec, verify(spec, 5000), 5000)
            self.assertIs(z3.main_ctx(), original)
            unrelated = [z3.Int(f"tmp{i}") for i in range(100)]
            with proof._isolated_solver():
                self.assertIsNot(z3.main_ctx(), unrelated[0].ctx)
                self.assertEqual(proof._replay(path, spec, 5000).status, "proved")
            query = path / "01-byte_unique.smt2"
            query.write_text(
                query.read_text().replace("(check-sat)", "(assert false)\n(check-sat)")
            )
            with (
                self.assertRaisesRegex(ValueError, "Stored query differs"),
                proof._isolated_solver(),
            ):
                proof._replay(path, spec, 5000)
            self.assertIs(z3.main_ctx(), original)

    def test_packed_component_and_scalar_offsets(self):
        from layoutlab.machine_oracle import execute

        s = proof.Case(2, 3, 65, 32, True, True)
        # Batch 1, head 2, row 64, last channel, in the second tile.
        for slot, field in enumerate("qkv"):
            address = execute(proof.lowering(s, field)["program"], {}, [5, 1, 0, 31])
            self.assertEqual(address, (((65 + 64) * 3 + slot) * 3 + 2) * 32 + 31)
        # For a nonterminal point the two scalar layout orders differ.
        index = [4, 0, 1]
        self.assertEqual(execute(proof.lowering(s, "lse")["program"], {}, index), 4 * 65 + 1)
        self.assertEqual(
            execute(proof.lowering(s, "delta")["program"], {}, index), (65 + 1) * 3 + 1
        )
        self.assertIsNone(execute(proof.lowering(s, "k")["program"], {}, [5, 1, 1, 31]))

    def test_mask_cannot_prevent_eager_arithmetic_fault(self):
        from layoutlab.machine_oracle import ArithmeticFault, execute

        s = proof.Case(1, 8, 2796197, 32, True, False)
        self.assertLess(s.t * 3 * s.h * s.d, 2**31 - 4096)
        self.assertGreater(((s.t + 63) // 64) * 64 * 3 * s.h * s.d, 2**31)
        program = proof.lowering(s, "q")["program"]
        with self.assertRaises(ArithmeticFault) as error:
            execute(program, {}, [7, (s.t - 1) // 64, 63, 31])
        self.assertEqual(error.exception.site, "row_start")
        self.assertEqual(error.exception.details["mathematical"], 2147499488)

    def test_unknown_or_invalid_never_count_as_success(self):
        for status in ("unknown", "invalid"):
            answer = SimpleNamespace(status=status, reason="failed", witness=None)
            with (
                patch("layoutlab.verify.verify", return_value=answer),
                self.assertRaisesRegex(ValueError, status),
            ):
                proof.run()
