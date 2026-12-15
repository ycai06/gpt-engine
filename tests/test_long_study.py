import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from engine.long_study import (
    StudyStopped, other_sm, parse_args, require_healthy, schedule, telemetry, wait_for_gpu,
)
from engine.study_report import summarize


class LongStudyTests(unittest.TestCase):
    def args(self, *flags):
        return parse_args(["results.jsonl", "--minutes", "3", *flags])

    def test_context_and_targets_held_constant(self):
        args = self.args("--long-context", "--targets", "32768", "--backends", "flash", "sdpa")
        sizes = [(length, args.targets_per_update // length) for _, _, length in args.shapes]
        self.assertEqual(sizes, [(1024, 4), (2048, 2), (4096, 1)])
        self.assertEqual((args.context, args.steps, args.eval_backend), (4096, 8, "sdpa"))
        self.assertEqual(len(set(shape for shape, _ in schedule(args, 0))), 3)
        first = dict(schedule(args, 0))
        second = dict(schedule(args, 1))
        self.assertEqual(second, {shape: order[::-1] for shape, order in first.items()})
        self.assertEqual(next(iter(second)), args.shapes[1])

    def test_single_length_can_share_position_table(self):
        args = self.args("--lengths", "1024", "--model-context", "4096")
        self.assertEqual((args.shapes, args.context), ([(128, 4, 1024)], 4096))

    def test_legacy_shape_and_budget(self):
        args = self.args("--length-sweep")
        self.assertEqual({s[2] for s in args.shapes}, {128, 256, 512})
        self.assertEqual((args.targets_per_update, args.context, args.eval_backend), (1024, 512, "reference"))

    def test_bad_plans_rejected(self):
        for flags in [
            ("--long-context", "--targets-per-update", "1024"),
            ("--long-context", "--targets", "5000"),
            ("--graph", "--steps", "3"),
            ("--long-context", "--eval-length", "2048"),
            ("--lengths", "1024", "1024"),
            ("--backends", "flash", "flash"),
            ("--lengths", "4096", "--model-context", "2048"),
            ("--allow-pid", "500"),
        ]:
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.args(*flags)

    @patch("engine.long_study.os.getpid", return_value=7)
    @patch("engine.long_study.smi", side_effect=["60, 200, 87, 12000", "7\n11"])
    def test_device_and_process_telemetry(self, smi, _):
        self.assertEqual(telemetry("GPU-test")["other_compute_pids"], [11])
        self.assertTrue(all(call.args[:2] == ("-i", "GPU-test") for call in smi.call_args_list))

    @patch("engine.long_study.os.getpid", return_value=7)
    @patch("engine.long_study.subprocess.check_output", return_value=(
        "# gpu pid type sm mem\n0 7 C 70 35\n0 11 C 15 2\n0 12 G - -\n"
    ))
    def test_process_utilization_samples(self, _, __):
        args = self.args("--max-other-sm", "10")
        status = dict(celsius=50, other_sm_percent=other_sm("0"))
        self.assertEqual(status["other_sm_percent"], {11: 15})
        with self.assertRaisesRegex(StudyStopped, "external_load"):
            require_healthy(status, args)

    def test_busy_and_hot_gpu_policies(self):
        args = self.args("--exclusive-compute", "--allow-pid", "12", "--max-idle-util", "30",
                         "--min-free-mib", "6000", "--idle-samples", "1")
        quiet = dict(celsius=50, gpu_percent=20, free_mib=9000, other_compute_pids=[12])
        self.assertEqual(wait_for_gpu(Mock(return_value=quiet), args, time.monotonic() + 5), quiet)
        for change in [dict(other_compute_pids=[13]), dict(free_mib=5000), dict(gpu_percent=31)]:
            with self.assertRaisesRegex(StudyStopped, "gpu_not_quiet"):
                wait_for_gpu(Mock(return_value={**quiet, **change}), args, time.monotonic() + 5)
        with self.assertRaisesRegex(StudyStopped, "external_compute"):
            require_healthy({**quiet, "other_compute_pids": [12, 13]}, args)
        with self.assertRaisesRegex(StudyStopped, "temperature"):
            require_healthy({**quiet, "celsius": 83}, args)
        with self.assertRaisesRegex(StudyStopped, "deadline"):
            wait_for_gpu(Mock(return_value=quiet), args, time.monotonic() - 1)

    @patch("engine.long_study.time.monotonic", side_effect=[1, 1, 3, 3])
    def test_deadline_after_slow_telemetry(self, _):
        args = self.args("--idle-samples", "1", "--max-idle-util", "20")
        quiet = dict(celsius=50, gpu_percent=2, free_mib=9000, other_compute_pids=[])
        with self.assertRaisesRegex(StudyStopped, "deadline"):
            wait_for_gpu(Mock(return_value=quiet), args, deadline=2)

    def test_report_excludes_incomplete_pairs_and_reads_memory(self):
        header = dict(steps=5, backends=["flash", "sdpa"], targets_per_update=4096, log_every=3, eval_length=128)
        config = dict(width=128, layers=4)
        rows = [header]
        for seed, mode, through in [(10, "flash", 5), (10, "sdpa", 5), (11, "flash", 5), (11, "sdpa", 3)]:
            rows.append(dict(event="trial_start", seed=seed))
            for step in ([3, 5] if through == 5 else [3]):
                rows.append(dict(config=config, seed=seed, backend=mode, length=4096, batch=1,
                                 step=step, targets=step*4096, loss=2, validation=1,
                                 validation_at_training_length=1.25, parameters=100,
                                 seconds=step*(1 if mode=="flash" else 2),
                                 peak_bytes=1024, peak_reserved_bytes=8192))
        rows.append(dict(event="stopped", reason="deadline"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trial.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            flash, sdpa = summarize(path)
            self.assertEqual(flash["seeds"], 1)
            self.assertEqual(flash["median_targets_s"], 4096)
            self.assertEqual(flash["speed_ratio_vs_sdpa_min_median_max"], [2, 2, 2])
            self.assertEqual(sdpa["median_peak_reserved_bytes"], 8192)
            self.assertEqual(sdpa["median_validation_at_training_length"], 1.25)


if __name__ == "__main__":
    unittest.main()
