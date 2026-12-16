"""Small fault witnesses for the independent flash launch model."""

import unittest
from unittest.mock import patch

from engine import flash_ownership as model
from engine.flash_ownership import (
    OwnershipError,
    Shape,
    check_bounds,
    offset_bounds,
    verify_case,
)


class FlashOwnershipTests(unittest.TestCase):
    def test_source_and_launch_matrix(self):
        self.assertEqual(len(set(model.cases())), 412)
        self.assertEqual(
            model.check(),
            {"cases": 412, "rows": 737644, "pairs_per_pass": 207671664},
        )

    def test_boundary_dispatch_and_counts(self):
        for t, bf16, block in [(511, False, 32), (512, False, 64), (511, True, 64)]:
            s = Shape(1, 2, t, 32, packed=True, bf16=bf16)
            self.assertEqual(s.block, block)
            self.assertEqual(verify_case(s), t * (t + 1))
        self.assertEqual(Shape(1, 1, 512, 128, bf16=True).block, 32)

    def test_int32_limits_without_allocations(self):
        self.assertEqual(check_bounds(Shape(1, 16384, 1023, 128))["padded_elements"], 2**31)
        check_bounds(Shape(1, 65535, 1, 16))
        for shape, reason in [
            (Shape(1, 65536, 1, 16), "grid"),
            (Shape(1, 1, (2**31 - 4096) // 32, 32), "storage"),
            (Shape(1, 16385, 1023, 128), "padded"),
            (Shape(1, 1, 0, 32), "dimensions"),
            (Shape(1, 1, 1, 24), "dimensions"),
        ]:
            with self.subTest(shape=shape), self.assertRaisesRegex(OwnershipError, reason):
                check_bounds(shape)

    def test_old_guard_missed_masked_packed_overflow(self):
        s = Shape(1, 8, 2796197, 32, packed=True)
        bounds = offset_bounds(s)
        self.assertLess(bounds["elements"], 2**31 - 4096)
        self.assertEqual(bounds["qkv_local"], 2147499519)
        # Enumerate the last lane directly, independently of the formula in offset_bounds.
        last = (s.length - 1) // s.block * s.block + s.block - 1
        self.assertGreaterEqual(last, s.length)
        self.assertEqual((model._addresses(s, 7, last)[2] + 1) * 32 - 1, bounds["qkv_local"])
        with self.assertRaisesRegex(OwnershipError, "padded"):
            verify_case(s)

    def test_dropped_and_duplicated_programs(self):
        s = Shape(1, 1, 33, 32)
        for starts, reason in [
            ([0], "L missing writer at row 32"),
            ([0, 0, 32], "L duplicate writer"),
        ]:
            jobs = [(0, x) for x in starts]
            with (
                patch.object(model, "_programs", return_value=jobs),
                self.assertRaisesRegex(OwnershipError, reason),
            ):
                verify_case(s)

    def test_packed_slice_alias(self):
        normal = model._addresses

        def alias(s, head, lane):
            l, o, q, k, _ = normal(s, head, lane)
            return l, o, q, k, k

        with (
            patch.object(model, "_addresses", alias),
            self.assertRaisesRegex(OwnershipError, "address mismatch"),
        ):
            verify_case(Shape(2, 3, 33, 32, packed=True))

    def test_tail_lane_stored(self):
        with (
            patch.object(model, "_live", lambda i, t: i <= t),
            self.assertRaisesRegex(OwnershipError, "L out of bounds at row 33"),
        ):
            verify_case(Shape(1, 1, 33, 32))

    def test_future_key_included(self):
        normal = model._key_mask
        with (
            patch.object(model, "_key_mask", lambda s, i, k: normal(s, i + 1, k)),
            self.assertRaisesRegex(OwnershipError, "forward wrong pair set head=0 i=0 j=1"),
        ):
            verify_case(Shape(1, 1, 2, 16))

    def test_backward_missing_and_duplicated_tiles(self):
        normal = model._tile_pairs

        def wrong_tiles(s, op, start):
            for pair in normal(s, op, start):
                if op == target and pair == (32, 0):
                    if repeat:
                        yield pair
                        yield pair
                else:
                    yield pair

        for target in ("dq", "dkv"):
            for repeat, reason in [(True, "duplicate pair"), (False, "wrong pair set")]:
                with (
                    self.subTest(target=target, repeat=repeat),
                    patch.object(model, "_tile_pairs", wrong_tiles),
                    self.assertRaisesRegex(OwnershipError, f"{target} {reason} head=0 i=32"),
                ):
                    verify_case(Shape(1, 1, 33, 32))

    def test_joint_dispatch_and_transposed_tail(self):
        joint = [s for s in model.cases() if s.joint]
        self.assertEqual(len(joint), 41)
        self.assertTrue(all(s.packed and s.width == 32 and s.bf16 for s in joint))
        s = Shape(1, 1, 65, 32, packed=True, bf16=True)
        # The last tile has one valid query. It contributes to key 0 and to itself.
        self.assertEqual(model._query_mask(s, 0, 64), 1 << 64)
        self.assertEqual(model._query_mask(s, 64, 64), 1 << 64)
        self.assertEqual(model._query_mask(s, 65, 64), 0)

    def test_joint_phase_ownership(self):
        s = Shape(1, 1, 65, 32, packed=True, bf16=True)
        kv = ("dkv", 0, True)
        dq = ("dq", 0, False)
        for phases, reason in [
            ((kv,), "phase mismatch"),
            ((kv, kv), "duplicate pair"),
            ((dq, kv), "phase mismatch"),
            ((kv, ("dq", 64, False)), "wrong owner"),
            ((("dkv", 0, False), dq), "axes"),
        ]:
            with (
                self.subTest(phases=phases),
                patch.object(model, "_joint_phases", return_value=phases),
                self.assertRaisesRegex(OwnershipError, reason),
            ):
                verify_case(s)

    def test_joint_kv_reversed_causality(self):
        s = Shape(1, 1, 64, 32, packed=True, bf16=True)
        # Using a prefix instead of a suffix transposes the causal triangle.
        with (
            patch.object(model, "_query_mask", model._key_mask),
            self.assertRaisesRegex(OwnershipError, "dkv wrong pair set head=0 i=63 j=0"),
        ):
            verify_case(s)

    def test_joint_kv_unmasked_query_tail(self):
        s = Shape(1, 1, 65, 32, packed=True, bf16=True)
        normal = model._query_mask

        def leak(shape, j, q0):
            return normal(shape, j, q0) | ((1 << shape.length) if j == 0 and q0 == 64 else 0)

        with (
            patch.object(model, "_query_mask", leak),
            self.assertRaisesRegex(OwnershipError, "dkv wrong pair set head=0 i=65 j=0"),
        ):
            verify_case(s)
