"""Exercise the offline report audit without executing any benchmark."""

import json
import tempfile
import unittest
from itertools import product
from pathlib import Path
from shutil import copyfile

from engine.verify_attention import (
    GPU,
    ROOT,
    check,
    check_layout,
    check_race,
    check_stride,
    check_sweep,
)

TAILS = (255, 257, 511, 513, 1023, 1025)


def synthetic_tails():
    header = {
        "seed": 7350,
        "rounds": 101,
        "device": "NVIDIA GeForce RTX 5080",
        "torch": "2.11.0+cu130",
        "triton": "3.6.0",
    }
    yield header
    for h, t in product((4, 8, 12), TAILS):
        results = {}
        # Include a slower tuned case. Verification must not select for speed.
        for name, time in (("flash", 15), ("sdpa", 12), ("legacy", 17)):
            results[name] = {
                "median_us": time,
                "samples_us": [time] * 101,
                "relative_l2": [0, 0] if name == "sdpa" else [0.001, 0.002],
                "matches_flash": name != "sdpa",
            }
        yield {"heads": h, "length": t, "results": results}


def write_log(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


class VerifyAttentionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "attention-tails.jsonl"

    def test_full_audit_with_mocked_tails(self):
        for name in (
            "attention-race.jsonl",
            "launch-sweep.jsonl",
            "stride-gpu.json",
            "stride-cpu.json",
            "layout-proof.json",
        ):
            copyfile(ROOT / name, self.root / name)
        with self.assertRaises(FileNotFoundError):
            check(self.root)
        write_log(self.path, synthetic_tails())
        report = check(self.root)
        self.assertEqual(report["race"]["shapes"], 9)
        self.assertEqual(report["tails"]["shapes"], 18)
        self.assertEqual(report["tails"]["flash_wins"], {"sdpa": 0, "legacy": 18})
        self.assertEqual(report["sweep"], {"timed": 441, "rejected": 27})
        self.assertEqual(report["layout"]["proved"], 1415)

    def test_tails_protocol_and_numerics(self):
        for fault in (
            "seed",
            "missing",
            "duplicate",
            "method",
            "median",
            "samples",
            "zero",
            "nan",
            "bool",
            "flag",
            "legacy",
            "sdpa",
            "large",
            "negative",
        ):
            with self.subTest(fault=fault):
                rows = list(synthetic_tails())
                results = rows[1]["results"]
                flash = results["flash"]
                match fault:
                    case "seed":
                        rows[0]["seed"] = 7300
                    case "missing":
                        rows.pop()
                    case "duplicate":
                        rows[1] = rows[2]
                    case "method":
                        del results["legacy"]
                    case "median":
                        flash["median_us"] += 1
                    case "samples":
                        flash["samples_us"].pop()
                    case "zero":
                        flash["samples_us"][0] = 0
                    case "nan":
                        flash["samples_us"][0] = float("nan")
                    case "bool":
                        flash["samples_us"][0] = True
                    case "flag":
                        results["legacy"]["matches_flash"] = False
                    case "legacy":
                        results["legacy"]["relative_l2"][0] = 0.0001
                    case "sdpa":
                        results["sdpa"]["relative_l2"][1] = 0.0001
                    case "large" | "negative":
                        for method in ("flash", "legacy"):
                            results[method]["relative_l2"][0] = (
                                0.2 if fault == "large" else -1
                            )
                write_log(self.path, rows)
                with self.assertRaises(ValueError):
                    check_race(self.path, 7350, TAILS)

    def test_duplicate_json_key(self):
        write_log(self.path, synthetic_tails())
        self.path.write_text(
            self.path.read_text().replace('{"seed":', '{"seed":0,"seed":', 1)
        )
        with self.assertRaisesRegex(ValueError, "Duplicate JSON"):
            check_race(self.path, 7350, TAILS)

    def test_sweep_integrity(self):
        for fault in ("duplicate", "rejection", "missing", "median", "nonfinite"):
            with self.subTest(fault=fault):
                rows = [
                    json.loads(line)
                    for line in (ROOT / "launch-sweep.jsonl").read_text().splitlines()
                ]
                forward = next(r for r in rows[1:] if r["part"] == "forward")["results"]
                delta = next(r for r in rows[1:] if r["part"] == "delta")
                match fault:
                    case "duplicate":
                        forward[0] = forward[1]
                    case "rejection":
                        delta["rejected"][0][2] = "resources"
                    case "missing":
                        delta["rejected"].pop()
                    case "median":
                        forward[0]["median_us"] /= 2
                    case "nonfinite":
                        forward[0]["samples_us"][0] = float("inf")
                write_log(self.path, rows)
                with self.assertRaises(ValueError):
                    check_sweep(self.path)

    def test_stride_control_and_fault(self):
        for device, suffix in (("cpu", "cpu"), (GPU, "gpu")):
            for length, view, value in (
                (2, "missing-three", 0),
                (1, "missing-three", 1),
                (513, "packed", 0.1),
                (31, "correct", -0.1),
            ):
                with self.subTest(device=device, length=length, view=view):
                    data = json.loads((ROOT / f"stride-{suffix}.json").read_text())
                    row = next(
                        r
                        for r in data["rows"]
                        if r["length"] == length and r["view"] == view
                    )
                    row["max_gradient_error"] = value
                    self.path.write_text(json.dumps(data))
                    with self.assertRaises(ValueError):
                        check_stride(self.path, device)

    def test_layout_binding(self):
        for field, replacement in (
            ("source_sha256", "0" * 64),
            ("proved", 1414),
            ("cases", 55),
            ("queries", 0),
            ("refuted", 17),
            ("negative_controls", {}),
        ):
            with self.subTest(field=field):
                proof = json.loads((ROOT / "layout-proof.json").read_text())
                proof[field] = replacement
                self.path.write_text(json.dumps(proof))
                with self.assertRaises(ValueError):
                    check_layout(self.path)
