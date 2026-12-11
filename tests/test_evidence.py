import json
import tempfile
import unittest
from pathlib import Path

from engine.time_to_loss import report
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
