"""Offline integrity checks for event-based training logs."""

import io
import json
import unittest
from unittest.mock import Mock

from engine.study_report import summarize


def records():
    header = dict(steps=4, seed=7, seeds=1, graph=True, context=4096, shapes=[[128, 4, 1024]],
                  backends=["flash", "sdpa"], eval_length=128, eval_at_training_length=True,
                  targets_per_update=4096, log_every=2, minutes=3)
    rows = [header]
    for backend in header["backends"]:
        rows.append(dict(event="trial_start", seed=7, backend=backend, shape=[128, 4, 1024]))
        for step in (2, 4):
            rows.append(dict(
                seed=7, backend=backend, length=1024, batch=4,
                config=dict(width=128, heads=4, layers=4, context=4096), parameters=1383168,
                step=step, targets=step * 4096, seconds=step * (1 if backend == "flash" else 2),
                validation=1.8, validation_at_training_length=1.9, loss=1.7,
                peak_bytes=1024, peak_reserved_bytes=2048, eval_peak_bytes=512, eval_peak_reserved_bytes=2048,
            ))
    rows.append(dict(event="finished", seed_rounds=1))
    return rows


def report(rows):
    path = Mock()
    path.open.return_value = io.StringIO("".join(json.dumps(r) + "\n" for r in rows))
    return list(summarize(path))


class LongStudyReportTests(unittest.TestCase):
    def test_stopped_log_only_reports_completed_pairs(self):
        rows = records()
        rows[0]["seeds"] = 2
        rows[-1:] = [dict(rows[1], seed=8), dict(rows[2], seed=8),
                     dict(rows[1], seed=8, event="stopped", reason="external_load")]
        flash, sdpa = report(rows)
        self.assertEqual(flash["seed_ids"], [7])
        self.assertEqual(sdpa["study_status"], "stopped")
        self.assertEqual(sdpa["stop_reason"], "external_load")
        self.assertEqual(flash["median_seconds_to_target"], 2)
        self.assertEqual(report([rows[0], dict(event="stopped", reason="gpu_not_quiet")]), [])

    def test_rejects_cross_arm_config_drift(self):
        for change in (dict(heads=8), dict(context=2048), dict(layers=8)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                rows = records()
                for row in rows[5:7]:
                    row["config"].update(change)
                report(rows)

    def test_rejects_bad_trajectory_or_plan(self):
        for line, change in [
            (0, dict(steps=False)), (0, dict(log_every=0)), (0, dict(targets_per_update=0)),
            (0, dict(backends=["flash", "flash"])), (0, dict(shapes=[[128, 4, 1000]])),
            (0, dict(seeds=2)), (0, dict(minutes=float("inf"))),
            (1, dict(seed=8)), (1, dict(backend="sdpa")), (1, dict(event="unknown")),
            (3, dict(seconds=1)), (3, dict(peak_bytes=999)), (3, dict(peak_reserved_bytes=512)),
            (5, dict(validation_at_training_length=float("nan"))), (6, dict(parameters=1)),
            (6, dict(targets=7)), (6, dict(validation_at_training_length=None)),
            (-1, dict(seed_rounds=2)), (-1, dict(event="stopped", reason="unknown")),
        ]:
            with self.subTest(line=line, change=change), self.assertRaises(ValueError):
                rows = records()
                rows[line].update(change)
                report(rows)

    def test_rejects_unfinished_false_finish_and_trailing_records(self):
        rows = records()
        for invalid in [[], rows[:-1], rows[:4] + rows[-1:], rows + rows[-1:],
                        rows[:1] + rows[2:], rows[:2] + rows[1:], rows[:3] + [None]]:
            with self.subTest(count=len(invalid)), self.assertRaises(ValueError):
                report(invalid)

    def test_single_backend_has_no_relative_performance(self):
        rows = records()
        rows[0]["backends"] = ["flash"]
        result, = report(rows[:4] + rows[-1:])
        self.assertEqual(result["median_targets_s"], 4096)
        self.assertEqual(result["study_status"], "finished")
        self.assertFalse(any(key.startswith(("speed_ratio", "faster_than")) for key in result))
