import json
import tempfile
import unittest
from pathlib import Path

from engine.mixed_report import (
    COLUMNS,
    CORPUS,
    LENGTHS,
    MAIN,
    PACKED,
    SIZES,
    load_trials,
    summarize,
)


def trial(seed, mode, seconds=10, val=1.6, w=128, layers=4, length=256):
    return {
        "seed": seed,
        "width": w,
        "layers": layers,
        "length": length,
        "mode": mode,
        "parameters": {128: 989952, 256: 6711808, 384: 14786304}[w],
        "observations": [
            [1000, 1.0, 1.5, 1.8, 3000, 60, 100, 1024],
            [2000, seconds, 1.4, val, 2000, 60, 100, 1024],
        ],
    }


class MixedReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "mixed.jsonl"
        self.header = {
            "device": "gpu",
            "torch": "2.11",
            "triton": "3.6",
            "corpus": CORPUS,
            "start": 10,
            "steps": 2000,
            "targets": 2048,
            "validation_length": 256,
            "columns": COLUMNS,
        }

    def write(self, *rows):
        self.path.write_text("\n".join(map(json.dumps, [self.header, *rows])) + "\n")

    def test_legacy_header_and_partial_resume(self):
        self.write()
        header, jobs = load_trials(self.path)
        self.assertEqual(header["modes"], list(MAIN))
        self.assertEqual(jobs, {})
        row = trial(10, MAIN[0])
        self.write(row)
        self.assertEqual(load_trials(self.path)[1], {(10, 128, 4, 256, MAIN[0]): row})
        self.assertEqual(list(summarize(self.path)), [])
        self.write(row, row)
        with self.assertRaisesRegex(ValueError, "duplicate trial"):
            load_trials(self.path)

    def test_matched_ratios_ignore_incomplete_seeds(self):
        # The ratio of medians is 1.5. The median within-seed ratio is 2.
        rows = []
        for seed, seconds, base, loss, ref in [
            (10, 2, 6, 1.6, 1.4),
            (11, 4, 4, 1.8, 1.5),
            (12, 50, 100, 1.3, 1.6),
        ]:
            rows.extend(
                [
                    trial(seed, "flash-bf16", seconds, loss),
                    trial(seed, "flash-fp32", base, ref),
                    trial(seed, "sdpa-bf16"),
                    trial(seed, "sdpa-fp32"),
                ]
            )
        self.write(*reversed(rows), trial(13, "flash-bf16", 50), trial(13, "flash-fp32", 2))
        result = next(r for r in summarize(self.path, target=1.7) if r["baseline"] == "flash-fp32")
        self.assertEqual(result["seed_ids"], [10, 11, 12])
        self.assertEqual(result["median_speedup"], 2)
        self.assertEqual((result["wins"], result["ties"]), (2, 1))
        self.assertAlmostEqual(result["median_validation_delta"], 0.2)
        self.assertEqual(result["median_seconds"], 4)
        self.assertEqual(result["median_targets_s"], 2048 * 2000 / 4)
        self.assertEqual(result["median_peak_bytes"], 3000)
        self.assertEqual(result["reached"], 2)
        self.assertIsNone(result["median_seconds_to_target"])
        self.assertEqual(result["baseline_median_seconds_to_target"], 6)
        self.assertTrue(all(r["median_seconds_to_target"] == 1 for r in summarize(self.path)))

    def test_packed_quartets_and_strict_coverage(self):
        self.header["modes"] = list(PACKED)
        rows = [
            trial(10, mode, 5 if mode == "flash-packed-bf16" else 10, w=w, layers=l, length=t)
            for w, l in SIZES
            for t in LENGTHS
            for mode in PACKED
        ]
        self.write(*rows)
        summaries = list(summarize(self.path, expected_seeds=1))
        self.assertEqual(len(summaries), 36)
        packed = [
            r
            for r in summaries
            if r["mode"] == "flash-packed-bf16" and r["baseline"] == "sdpa-packed-bf16"
        ]
        self.assertEqual(len(packed), 9)
        self.assertTrue(all(r["median_speedup"] == 2 for r in packed))
        self.write(*rows[:-1])
        with self.assertRaisesRegex(ValueError, "complete seeds"):
            load_trials(self.path, expected_seeds=1)
        rows[-1]["seed"] = 11
        self.write(*rows)
        with self.assertRaisesRegex(ValueError, "complete seeds"):
            load_trials(self.path, expected_seeds=1)

    def test_invalid_metadata_or_observations(self):
        for key, value in [
            ("parameters", 0),
            ("mode", "flash-packed-bf16"),
            ("seed", 9),
            ("length", 128),
            ("layers", 3),
            ("observations", []),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.write({**trial(10, MAIN[0]), key: value})
                load_trials(self.path)
        for i, value in enumerate([1999, 1, False, float("nan"), 0, 84, float("inf"), -1]):
            with self.subTest(column=COLUMNS[i]), self.assertRaises(ValueError):
                row = trial(10, MAIN[0])
                row["observations"][1][i] = value
                self.write(row)
                load_trials(self.path)
        self.header["columns"] = list(reversed(COLUMNS))
        self.write()
        with self.assertRaisesRegex(ValueError, "header"):
            load_trials(self.path)
        for content in ("", "{}", "{broken"):
            with self.subTest(content=content), self.assertRaises(ValueError):
                self.path.write_text(content)
                load_trials(self.path)
