"""Exercise the study CLI with a fake clock and no CUDA, PyTorch or corpus dependency."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec, module_from_spec
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from engine.mixed_report import CORPUS, MAIN, PACKED, load_trials


def offline_runner():
    # Execute a private copy so test doubles do not leak into GPU tests.
    spec = find_spec("engine.mixed_study")
    runner = module_from_spec(spec)
    deps = {
        name: MagicMock()
        for name in (
            "torch",
            "triton",
            "engine.data",
            "engine.long_study",
            "engine.model",
            "engine.step",
            "engine.train",
        )
    }
    deps["torch"].__version__ = "2.11"
    deps["triton"].__version__ = "3.6"
    deps["torch"].cuda.get_device_name.return_value = "test GPU"
    deps["engine.data"].SHA = CORPUS
    deps["engine.data"].corpus.return_value = ("training", "validation")
    with patch.dict(sys.modules, deps):
        spec.loader.exec_module(runner)
    runner.time = Mock()
    runner.time.monotonic.return_value = 100.0
    return runner


def fake_trial(data, validation, seed, width, layers, length, mode, steps, deadline):
    return {
        "seed": seed,
        "width": width,
        "layers": layers,
        "length": length,
        "mode": mode,
        "parameters": {128: 989952, 256: 6711808, 384: 14786304}[width],
        "observations": [[1000, 1.0, 2.0, 1.8, 2048, 60, 150, 1024]],
    }


class MixedRunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "runs.jsonl"
        self.runner = offline_runner()
        self.runner.trial = Mock(side_effect=fake_trial)

    def invoke(self, *flags, steps=1000, seeds=1, start=42, minutes=1):
        argv = [
            "mixed_study",
            str(self.path),
            "--steps",
            str(steps),
            "--seeds",
            str(seeds),
            "--start",
            str(start),
            "--minutes",
            str(minutes),
            *flags,
        ]
        with (
            patch.object(sys, "argv", argv),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            self.runner.main()

    def test_invalid_inputs_do_not_initialize_or_write(self):
        for args in [
            {"minutes": 0},
            {"minutes": "nan"},
            {"minutes": 601},
            {"seeds": 0},
            {"start": -1},
            {"steps": 0},
            {"steps": 1500},
        ]:
            with self.subTest(args=args), self.assertRaises(SystemExit) as raised:
                self.invoke(**args)
            self.assertEqual(raised.exception.code, 2)
        self.runner.corpus.assert_not_called()
        self.runner.trial.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_resume_skips_completed_jobs_and_extends_seed_range(self):
        # Stop inside the first quartet. An interrupted trial should be retried.
        def stop(*args):
            return fake_trial(*args) if self.runner.trial.call_count <= 2 else None

        self.runner.trial.side_effect = stop
        self.invoke()
        _, partial = load_trials(self.path)
        self.assertEqual(len(partial), 2)
        self.runner.trial.reset_mock()
        self.runner.trial.side_effect = fake_trial
        self.invoke("--resume")
        self.assertEqual(self.runner.trial.call_count, 34)
        self.assertEqual(self.runner.trial.call_args_list[0].args[2:7], (42, 128, 4, 256, MAIN[2]))
        self.runner.trial.reset_mock()
        before = self.path.read_bytes()
        self.invoke("--resume")
        self.assertEqual(before, self.path.read_bytes())
        self.runner.trial.assert_not_called()
        self.invoke("--resume", seeds=2)
        self.assertEqual(self.runner.trial.call_count, 36)
        load_trials(self.path, expected_seeds=2)

    def test_packed_order_rotates_modes_and_training_lengths(self):
        self.invoke("--packed", seeds=4)
        header, rows = load_trials(self.path, expected_seeds=4)
        self.assertEqual(header["modes"], list(PACKED))
        # A fixed shape sees every mode first once across four rounds.
        for n in range(4):
            jobs = [key for key in rows if key[0] == 42 + n]
            self.assertEqual(jobs[0][3], (256, 512, 1024)[n % 3])
            modes = [key[-1] for key in jobs if key[1:4] == (128, 4, 256)]
            self.assertEqual(modes, list(PACKED[n:] + PACKED[:n]))
        self.assertEqual(self.runner.batch.call_count, 16)
        for call in self.runner.batch.call_args_list:
            self.assertEqual(call.args[2:], (8, 256, "cuda"))

    def test_refuse_overwrite_incompatible_resume_or_torn_record(self):
        self.invoke()
        self.runner.trial.reset_mock()
        before = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.invoke()
        for flags, args in [(("--packed",), {}), ((), {"start": 43}), ((), {"steps": 2000})]:
            with self.assertRaises(ValueError):
                self.invoke("--resume", *flags, **args)
            self.assertEqual(before, self.path.read_bytes())
        torn = before + b'{"seed":'
        self.path.write_bytes(torn)
        with self.assertRaises(ValueError):
            self.invoke("--resume")
        self.assertEqual(torn, self.path.read_bytes())
        self.runner.trial.assert_not_called()

    def test_legacy_header_and_valid_final_record_without_newline(self):
        self.invoke()
        lines = self.path.read_text().splitlines()
        header = json.loads(lines[0])
        del header["modes"]
        self.path.write_text(json.dumps(header) + "\n" + lines[1])
        self.runner.trial.reset_mock()
        self.invoke("--resume")
        self.assertEqual(self.runner.trial.call_count, 35)
        load_trials(self.path, expected_seeds=1)

    def test_deadline_includes_setup_and_prevents_next_trial(self):
        self.runner.time.monotonic.side_effect = [100, 159, 160]
        self.invoke()
        self.runner.trial.assert_called_once()
        self.assertEqual(self.runner.trial.call_args.args[-1], 160)
        self.assertEqual(len(load_trials(self.path)[1]), 1)

    def test_expired_chunk_drops_partial_trial(self):
        runner = offline_runner()
        runner.time.monotonic.side_effect = [10, 11, 15, 19]
        runner.TrainingStep.return_value.return_value.item.return_value = 2.0
        runner.torch.stack.return_value.mean.return_value.item.return_value = 1.75
        runner.torch.cuda.get_device_properties.return_value.uuid = "abc"
        runner.gpu_telemetry.return_value = {"celsius": 68, "watts": 150, "free_mib": 2400}
        result = runner.trial(
            "training", ["validation"], 42, 128, 4, 512, "flash-packed-bf16", 2000, 19
        )
        self.assertIsNone(result)
        self.assertEqual(runner.TrainingStep.return_value.call_count, 1000)
        self.assertEqual(runner.TrainingStep.call_args.args[-1], "flash-packed")
        self.assertEqual(runner.TrainingStep.call_args.kwargs, {"graph": True, "bf16": True})
        self.assertEqual(runner.batch.call_args.args[2:], (4, 512, "cuda"))
        runner.gpu_telemetry.assert_called_once_with("GPU-abc")
