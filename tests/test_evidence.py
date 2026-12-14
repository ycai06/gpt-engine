import json
import tempfile
import unittest
from pathlib import Path

from engine.sensitivity import compare
from engine.time_to_loss import load_trials, report
from engine.verify import ROOT, speed


class EvidenceTests(unittest.TestCase):
    def test_rejects_bad_throughput(self):
        record = json.loads((ROOT / "benchmark/compiled-graph.json").read_text())
        record["tokens_per_sec"] *= 2
        with self.assertRaisesRegex(ValueError, "Throughput mismatch"):
            speed(record)

    def test_rejects_duplicate_trial_and_false_first_crossing(self):
        records = [json.loads(x) for x in (ROOT / "time-to-loss.jsonl").read_text().splitlines()]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            path.write_text("\n".join(map(json.dumps, [*records[:-1], records[1]])))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                report(path)
            records[1]["observations"][0]["validation"] = 2.0
            path.write_text("\n".join(map(json.dumps, records)))
            with self.assertRaisesRegex(ValueError, "crossing"):
                report(path)

    def test_matched_crossings(self):
        path = ROOT / "time-to-loss.jsonl"
        trials = load_trials(path)
        count, results = compare(trials, 3.8)
        self.assertEqual(count, 4)
        self.assertEqual(results[8, False][1], 2)
        self.assertEqual(results[32, False][1], 2)
        for clock in ("seconds", "training_seconds"):
            _, baseline = compare(trials, 3, clock)
            for row in report(path):
                mode = row["batch"], row["precision"] == "bf16"
                self.assertEqual(baseline[mode][0], row[clock])
        for target in (2.9, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                compare(trials, target)

    def test_ties_and_incomplete_seeds(self):
        trials = load_trials(ROOT / "time-to-loss.jsonl")
        for trial in trials:
            trial["observations"] = [{"validation": 3, "seconds": 1}]
        trials[0]["observations"][0]["validation"] = 3.1
        count, results = compare(trials, 3)
        self.assertEqual(count, 3)
        self.assertEqual(set(results.values()), {(1, 0)})

    def test_rejects_backwards_clock(self):
        records = [json.loads(x) for x in (ROOT / "time-to-loss.jsonl").read_text().splitlines()]
        records[1]["observations"][1]["training_seconds"] = 0.001
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "records.jsonl"
            path.write_text("\n".join(map(json.dumps, records)))
            with self.assertRaisesRegex(ValueError, "elapsed"):
                report(path)

    def test_training_study_crossings(self):
        from engine.study_report import summarize

        path = ROOT / "flash-scaling.jsonl"
        rows = list(summarize(path, target=1.9))
        sizes = {r["parameters"]: r for r in rows if r["backend"] == "flash" and r["length"] == 256}
        self.assertEqual(len(sizes), 4)
        self.assertTrue(all(r["reached"] == 9 for r in sizes.values()))
        self.assertAlmostEqual(sizes[3421696]["median_seconds_to_target"], 24.58, places=2)
        missed = list(summarize(path, seed_limit=2, target=0))
        self.assertTrue(
            all(r["seeds"] == 2 and r["median_seconds_to_target"] is None for r in missed)
        )
        self.assertTrue(all(r["unseen_positions"] == (r["length"] == 128) for r in rows))

    def test_paired_graph_results(self):
        from engine.study_report import summarize

        rows = list(summarize(ROOT / "flash-graph.jsonl"))
        wins = {r["length"]: r["faster_than_sdpa"] for r in rows if r["backend"] == "flash"}
        self.assertEqual(wins, {128: 3, 256: 1, 512: 7})
