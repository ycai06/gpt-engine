"""Synthetic release logs exercise all 648 scheduled positions and follow-up controls."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path

from engine.joint_report import expected_job
from engine.mixed_report import COLUMNS, CORPUS, LENGTHS, SIZES
from engine.previous_flash import REVISION
from engine.verify_joint import KERNEL, check, check_followup, check_main, selected


def trial(seed, w, layers, t, variant):
    return {
        "seed": seed,
        "width": w,
        "layers": layers,
        "length": t,
        "variant": variant,
        "mode": "sdpa-packed-bf16" if variant == "sdpa" else "flash-packed-bf16",
        "parameters": {128: 989952, 256: 6711808, 384: 14786304}[w],
        "observations": [
            [i * 1000, i * (1.5 if variant == "joint" else 2.0), 2.0, 2.1, 5000, 62, 100, 8000]
            for i in range(1, 13)
        ],
        "evaluation": {"targets": 568302, "loss": 1.7},
    }


def write(path, header, rows):
    path.write_text("\n".join(map(json.dumps, [header, *rows])) + "\n")


class JointEvidenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.main = Path(tmp.name) / "joint-main.jsonl"
        self.follow = Path(tmp.name) / "joint-followup.jsonl"
        self.header = {
            "device": "NVIDIA GeForce RTX 5080",
            "torch": "2.11.0+cu130",
            "triton": "3.6.0",
            "steps": 12000,
            "flash_sha256": sha256(KERNEL.read_bytes()).hexdigest(),
            "corpus": CORPUS,
            "start": 7400,
            "columns": COLUMNS,
            "targets": 2048,
            "validation_length": 256,
            "baseline": REVISION,
        }
        self.rows = {expected_job(7400, n): trial(*expected_job(7400, n)) for n in range(648)}
        # Two outliers, in opposite directions. A smaller SDPA gap gets no repeat.
        self.keys = [(7400, 128, 4, 256), (7400, 128, 4, 512)]
        self.rows[(*self.keys[0], "sdpa")]["evaluation"]["loss"] = 1.72
        self.rows[(*self.keys[1], "sdpa")]["evaluation"]["loss"] = 1.68
        self.rows[7400, 128, 4, 1024, "sdpa"]["evaluation"]["loss"] = 1.701
        write(self.main, self.header, self.rows.values())
        self.digest = sha256(self.main.read_bytes()).hexdigest()
        self.meta = {
            k: self.header[k] for k in ("device", "torch", "triton", "steps", "flash_sha256")
        }
        self.meta.update(workspace=":4096:8", threshold=0.01, input_sha256=self.digest)
        self.repeats = [
            {**trial(*key, "sdpa"), "deterministic": flag}
            for key in self.keys
            for flag in (False, True)
        ]
        for n in range(4):
            for i, (w, layers) in enumerate(SIZES):
                for j, t in enumerate(LENGTHS):
                    order = ("joint", "sdpa") if (n + i + j) % 2 == 0 else ("sdpa", "joint")
                    for variant in order:
                        row = trial(7500 + n, w, layers, t, variant)
                        row["deterministic"] = True
                        self.repeats.append(row)
        write(self.follow, self.meta, self.repeats)

    def test_full_release_checks_and_summary(self):
        self.assertEqual(selected(self.rows), self.keys)
        text = io.StringIO()
        with redirect_stdout(text):
            check(self.main, self.follow)
        output = text.getvalue()
        self.assertIn("2592 training and sampled validation checkpoints", output)
        self.assertIn("216 full evaluations", output)
        self.assertIn("Selected 2", output)
        self.assertIn("0/2 selected gaps", output)
        self.assertIn("Fresh deterministic training  36 pairs", output)
        self.assertIn("median SDPA seconds / joint seconds 1.33333x", output)

    def test_main_requires_complete_protocol_and_kernel_digest(self):
        write(self.main, self.header, list(self.rows.values())[:-1])
        with self.assertRaisesRegex(ValueError, "24 complete seeds"):
            check_main(self.main)
        for field, value in [("flash_sha256", "a" * 64), ("torch", "other"), ("device", "CPU")]:
            write(self.main, {**self.header, field: value}, self.rows.values())
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_main(self.main)

    def test_legacy_equality_is_strict_on_all_samples_and_full_evaluation(self):
        row = self.rows[7400, 128, 4, 256, "legacy"]
        for column in (2, 3):
            row["observations"][4][column] += 1e-8
            write(self.main, self.header, self.rows.values())
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "sampled loss"):
                check_main(self.main)
            row["observations"][4][column] -= 1e-8
        row["evaluation"]["loss"] += 1e-8
        write(self.main, self.header, self.rows.values())
        with self.assertRaisesRegex(ValueError, "full loss"):
            check_main(self.main)

    def test_followup_binds_exact_main_bytes_and_metadata(self):
        for field, value in [
            ("threshold", 0.1),
            ("input_sha256", "f" * 64),
            ("flash_sha256", "b" * 64),
            ("triton", "unknown"),
            ("workspace", ""),
        ]:
            write(self.follow, {**self.meta, field: value}, self.repeats)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "metadata"):
                check_followup(self.follow, self.header, self.rows, self.digest)

    def test_missing_duplicate_extra_and_unexpected_control(self):
        r = self.repeats
        for rows in (r[:-1], r[1:], [r[0], *r], [*r, r[-1]], [*r[:4], r[5], r[4], *r[6:]]):
            write(self.follow, self.meta, rows)
            with self.assertRaises(ValueError):
                check_followup(self.follow, self.header, self.rows, self.digest)
        for index, field, value in [
            (0, "deterministic", 0),
            (1, "deterministic", False),
            (0, "length", 1024),
            (4, "seed", 7600),
            (4, "deterministic", False),
            (4, "observations", []),
            (4, "evaluation", {"targets": 568301, "loss": 1.5}),
        ]:
            rows = list(r)
            rows[index] = {**r[index], field: value}
            write(self.follow, self.meta, rows)
            with self.subTest(index=index, field=field), self.assertRaises(ValueError):
                check_followup(self.follow, self.header, self.rows, self.digest)
