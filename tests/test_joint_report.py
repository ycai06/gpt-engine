"""Offline protocol, pairing, and loss checks for the joint backward study."""

import json
import tempfile
import unittest
from itertools import permutations
from pathlib import Path

from engine.joint_report import FULL_TARGETS, expected_job, load_trials, summarize
from engine.mixed_report import COLUMNS, CORPUS
from engine.previous_flash import REVISION


def trial(ordinal):
    seed, w, layers, t, variant = expected_job(7400, ordinal)
    return {
        "seed": seed,
        "width": w,
        "layers": layers,
        "length": t,
        "variant": variant,
        "mode": "sdpa-packed-bf16" if variant == "sdpa" else "flash-packed-bf16",
        "parameters": {128: 989952, 256: 6711808, 384: 14786304}[w],
        "observations": [
            [1000, 1.0, 2.0, 2.2, 4096, 63, 150.0, 8192],
            [2000, 3.0, 1.8, 2.0, 2048, 63, 150.0, 8192],
        ],
        "evaluation": {"targets": FULL_TARGETS, "loss": 1.75},
    }


class JointReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "joint.jsonl"
        self.header = {
            "device": "test GPU",
            "torch": "2.11",
            "triton": "3.6",
            "corpus": CORPUS,
            "steps": 2000,
            "start": 7400,
            "targets": 2048,
            "validation_length": 256,
            "columns": COLUMNS,
            "baseline": REVISION,
            "flash_sha256": "a" * 64,
        }

    def write(self, rows):
        self.path.write_text("\n".join(map(json.dumps, [self.header, *rows])) + "\n")

    def test_order_matches_runner_and_counterbalances_each_shape(self):
        self.assertEqual(expected_job(7400, 0), (7400, 128, 4, 256, "joint"))
        self.assertEqual(expected_job(7400, 3), (7400, 128, 4, 512, "joint"))
        self.assertEqual(expected_job(7400, 9), (7400, 256, 8, 512, "sdpa"))
        self.assertEqual(expected_job(7400, 27), (7401, 256, 8, 512, "sdpa"))
        self.write(map(trial, range(24 * 27)))
        header, trials = load_trials(self.path, expected_seeds=24)
        self.assertEqual(header, self.header)
        self.assertEqual(len(trials), 648)
        all_orders = set(permutations(("joint", "legacy", "sdpa")))
        for shape in {key[1:4] for key in trials}:
            modes = [key[-1] for key in trials if key[1:4] == shape]
            orders = [tuple(modes[i : i + 3]) for i in range(0, len(modes), 3)]
            self.assertEqual(set(orders), all_orders)
            self.assertTrue(all(orders.count(order) == 4 for order in all_orders))

    def test_partial_prefix_and_strict_coverage(self):
        self.write([trial(0), trial(1)])
        self.assertEqual(list(summarize(self.path)), [])
        self.write(map(trial, range(29)))
        rows = list(summarize(self.path))
        self.assertEqual(len(rows), 18)
        self.assertTrue(all(r["seed_ids"] == [7400] for r in rows))
        for n in (0, 1, 2, True):
            with self.subTest(n=n), self.assertRaises(ValueError):
                load_trials(self.path, expected_seeds=n)

    def test_refuse_duplicate_skipped_or_reordered_trial(self):
        for indices in [(0, 0), (0, 2), (1, 0), (0, 1, 2, 6), (27,)]:
            self.write(map(trial, indices))
            with self.subTest(indices=indices), self.assertRaisesRegex(ValueError, "out of order"):
                load_trials(self.path)

    def test_header_and_row_protocol(self):
        for field, value in [
            ("start", -1),
            ("baseline", "b" * 40),
            ("flash_sha256", "g" * 64),
            ("targets", 512),
            ("steps", 1500),
            ("corpus", "a" * 64),
        ]:
            original = self.header[field]
            self.header[field] = value
            self.write([])
            with self.subTest(field=field), self.assertRaises(ValueError):
                load_trials(self.path)
            self.header[field] = original

        for field, value in [
            ("evaluation", {"targets": FULL_TARGETS - 1, "loss": 1.5}),
            ("evaluation", {"targets": FULL_TARGETS, "loss": float("nan")}),
            ("evaluation", {"targets": FULL_TARGETS, "loss": True}),
            ("parameters", 1),
            ("mode", "sdpa-packed-bf16"),
            ("variant", "new"),
            ("observations", trial(0)["observations"][:1]),
        ]:
            self.write([{**trial(0), field: value}])
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, ":2:"):
                load_trials(self.path)
        row = trial(0)
        row["observations"][1][1] = 0.5
        self.write([row])
        with self.assertRaisesRegex(ValueError, "timing"):
            load_trials(self.path)

    def test_paired_ratios_and_sensitivity(self):
        # A ratio of medians gives 6/4, whereas median paired speedup is 2.
        rows = list(map(trial, range(3 * 27)))
        for row in rows:
            n = row["seed"] - 7400
            other = row["variant"] != "joint"
            row["observations"][-1][1] = ([6, 4, 100] if other else [2, 4, 50])[n]
            if row["variant"] == "sdpa":
                row["evaluation"]["loss"] += [-0.025, 0.003, 0.02][n]
        self.write(rows)
        joint, sdpa = list(summarize(self.path))[:2]
        self.assertEqual((joint["baseline"], sdpa["baseline"]), ("legacy", "sdpa"))
        self.assertEqual(joint["median_speedup"], 2)
        self.assertEqual((joint["wins"], joint["ties"]), (2, 1))
        self.assertAlmostEqual(joint["median_speedup_after_1000"], 99 / 49)
        self.assertEqual(joint["wins_after_1000"], 2)
        self.assertEqual(joint["exact_both"], 3)
        self.assertEqual(sdpa["exact_full"], 0)
        self.assertAlmostEqual(sdpa["median_full_loss_delta"], -0.003)
        self.assertEqual([v["seed"] for v in sdpa["outliers"]], [7400, 7402])
        self.assertAlmostEqual(sdpa["outliers"][0]["delta"], 0.025)
        self.assertAlmostEqual(sdpa["outliers"][1]["delta"], -0.02)

    def test_equality_includes_every_loss_observation(self):
        rows = list(map(trial, range(3)))
        rows[1]["observations"][0][2] += 0.001
        rows[2]["observations"][1][3] += 0.001
        self.write(rows)
        for result in summarize(self.path):
            self.assertEqual(result["exact_points"], 1)
            self.assertEqual(result["sampled_points"], 2)
            self.assertEqual(result["exact_full"], 1)
            self.assertEqual(result["exact_sampled"], 0)
            self.assertEqual(result["exact_both"], 0)

    def test_short_run_has_no_trimmed_timing(self):
        self.header["steps"] = 1000
        rows = list(map(trial, range(3)))
        for row in rows:
            row["observations"].pop()
        self.write(rows)
        for result in summarize(self.path):
            self.assertIsNone(result["median_speedup_after_1000"])
            self.assertIsNone(result["wins_after_1000"])
