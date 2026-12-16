import unittest

from engine.joint_uncertainty import intervals


class IntervalTests(unittest.TestCase):
    def test_resamples_whole_seeds(self):
        rows = {}
        for seed in (0, 1):
            for i in range(9):
                for mode in ("joint", "sdpa"):
                    scale = 1 if mode == "joint" else (1 if seed == 0 else 4)
                    rows[seed, i, mode] = {
                        "observations": [[12000, scale]],
                        "evaluation": {"loss": 1 if mode == "sdpa" else seed + 1},
                    }
        (_, speed), (_, loss) = intervals(rows, draws=200)
        for actual, expected in zip(speed, (2, 1, 4), strict=True):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(loss, (0.5, 0, 1))
        del rows[0, 0, "joint"]
        with self.assertRaises(ValueError):
            list(intervals(rows))
