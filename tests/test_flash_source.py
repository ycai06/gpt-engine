"""Fault injection on the actual Triton source without importing torch or Triton."""

import ast
import hashlib
import unittest
from collections import Counter
from unittest.mock import patch

from engine.flash_source import SOURCE, SourceError, verify_source

_SUBSTITUTE = {
    "q": "k",
    "k": "q",
    "i": "j",
    "j": "i",
    "h": "t",
    "t": "h",
    "rows": "other",
    "K": "Q",
    "DK": "DV",
    "D": "T",
    "Q": "V",
    "H": "B",
    "V": "Q",
    "DV": "DK",
    "B": "D",
    "T": "H",
    "grad": "dv",
    "dv": "grad",
}


def faults(node):
    """Yield one local change at a time. No mutation survives to the next case."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float, bool):
        x = node.value
        yield "literal", {"value": not x if type(x) is bool else x + 1}
    elif isinstance(node, ast.Call):
        for i, (a, b) in enumerate(zip(node.args, node.args[1:])):
            if ast.dump(a) != ast.dump(b):
                yield "swap", {"args": node.args[:i] + [b, a] + node.args[i + 2 :]}
    elif isinstance(node, ast.BinOp):
        yield (
            "operator",
            {"op": ast.Sub() if isinstance(node.op, ast.Add) else ast.Add()},
        )
    elif isinstance(node, ast.Compare):
        for i, op in enumerate(node.ops):
            ops = node.ops.copy()
            ops[i] = ast.NotEq() if isinstance(op, ast.Eq) else ast.Eq()
            yield "compare", {"ops": ops}
    elif isinstance(node, ast.IfExp):
        yield "ifexp", {"body": node.orelse, "orelse": node.body}
    elif isinstance(node, ast.If):
        yield "conditional", {"test": ast.UnaryOp(op=ast.Not(), operand=node.test)}
    elif (
        isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Tuple)
        and len(node.slice.elts) == 2
    ):
        yield (
            "broadcast",
            {"slice": ast.Tuple(elts=node.slice.elts[::-1], ctx=ast.Load())},
        )
    elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        yield "name", {"id": _SUBSTITUTE.get(node.id, "undefined")}


class SourceTests(unittest.TestCase):
    def test_fault_sweep(self):
        tree = ast.parse(self.text)
        verify_source(ast.unparse(tree))
        tried = Counter()
        seen = set()
        for node in list(ast.walk(tree)):
            for tag, edits in faults(node):
                with patch.multiple(node, **edits):
                    source = ast.unparse(tree)
                tried[tag] += 1
                seen.add(hashlib.sha256(source.encode()).digest())
                with self.subTest(tag=tag, line=node.lineno, case=tried[tag]):
                    with self.assertRaises(SourceError) as error:
                        verify_source(source)
                    self.assertIsNone(error.exception.__cause__, "parse failure")
        self.assertEqual(
            tried,
            {
                "literal": 98,
                "swap": 172,
                "operator": 83,
                "compare": 34,
                "ifexp": 13,
                "conditional": 9,
                "broadcast": 26,
                "name": 559,
            },
        )
        self.assertEqual(len(seen), 994)

    @classmethod
    def setUpClass(cls):
        cls.text = SOURCE.read_text(encoding="utf-8")

    def reject(self, mutations):
        for before, after in mutations:
            with self.subTest(edit=(before, after)):
                self.assertIn(before, self.text)
                mutated = self.text.replace(before, after, 1)
                self.assertNotEqual(self.text, mutated)
                # Each control must be valid Python, so a parse error cannot hide a weak check.
                ast.parse(mutated)
                with self.assertRaises(SourceError):
                    verify_source(mutated)

    def test_current_source(self):
        result = verify_source()
        self.assertEqual(
            result["source_sha256"], hashlib.sha256(self.text.encode()).hexdigest()
        )
        self.assertEqual(result["widths"], (16, 32, 64, 128))
        self.assertEqual(result["blocks"], (32, 64))
        self.assertEqual(result["grid_limit"], 65535)
        self.assertEqual(result["numel_bound"], 2**31 - 4096)
        self.assertEqual(result["delta_tile"], 16)
        self.assertEqual(result["pad_multiple"], 64)
        self.assertEqual(result["padded_limit"], 2**31)

    def test_equivalent_polynomials_and_comments_need_no_digest_update(self):
        changed = "# alternate spelling\n" + self.text.replace(
            "(base + rows[:, None] * stride) * D",
            "D * base + D * stride * rows[:, None]",
        ).replace("3 * batch_start", "batch_start + batch_start + batch_start")
        self.assertNotIn("3 * batch_start", changed)
        self.assertIn("D * stride", changed)
        self.assertNotEqual(
            verify_source(changed)["source_sha256"], verify_source()["source_sha256"]
        )

    def test_head_and_lane_arithmetic(self):
        self.reject(
            [
                ("tl.program_id(1)", "tl.program_id(0)"),
                ("head * T", "head * H"),
                ("(head // H) * T * H", "(head // H) * T"),
                ("3 * batch_start", "2 * batch_start"),
                ("batch_start + head % H", "batch_start + head // H"),
                ("return base, base, base", "return base, base, 0"),
                ("3 * H if H else 1", "H if H else 1"),
                ("os: tl.constexpr = H", "os: tl.constexpr = 3 * H"),
                ("tl.program_id(0) * B", "tl.program_id(0) * (B - 1)"),
                (
                    "(base + rows[:, None] * stride) * D",
                    "base + rows[:, None] * stride * D",
                ),
                ("tl.arange(0, D)[None, :]", "tl.arange(0, D)[:, None]"),
                ("(obase + i[:, None] * os)", "(obase + i[:, None] * qs)"),
                ("qbase + rows[:, None] * qs", "qbase + rows[:, None] * os"),
                ("tl.program_id(0) * 16", "tl.program_id(0) * 8"),
            ]
        )

    def test_read_bindings_and_masks(self):
        self.reject(
            [
                ("X + offsets, rows[:, None] < T", "X + offsets, rows[:, None] <= T"),
                ("_read(Q, qbase, i,", "_read(Q, obase, i,"),
                ("_read(K, qbase, j,", "_read(K, qbase, i,"),
                ("_read(V, qbase, j,", "_read(K, qbase, j,"),
                ("_read(DO, obase, i,", "_read(DO, qbase, i,"),
                ("L + base + i, i < T", "L + base + i, i <= T"),
                ("Delta + obase + i * os", "Delta + base + i"),
                ("tl.where(i[:, None] >=", "tl.where(i[:, None] >"),
                ("valid = (i[:, None] < T)", "valid = (i[:, None] <= T)"),
                ("& (i[:, None] >= j", "& (i[:, None] <= j"),
                ("p = tl.where(valid,", "p = tl.where(~valid,"),
                ("_read(DO, 0, rows, N, D)", "_read(DO, 0, rows, N, D, 2)"),
            ]
        )

    def test_ownership_and_traversal(self):
        self.reject(
            [
                ("range(0, start + B, B)", "range(0, start, B)"),
                ("mass[:, None], i[:, None] < T", "mass[:, None], i[:, None] <= T"),
                ("L + base + i, peak", "L + obase + i, peak"),
                ("tl.log(mass), i < T", "tl.log(mass), i <= T"),
                ("lo = start if KV else 0", "lo = 0"),
                ("hi = T if KV else start + B", "hi = start + B"),
                ("i = other if KV else rows", "i = rows"),
                ("j = rows if KV else other", "j = other"),
                ("if KV:\n        tl.store", "if not KV:\n        tl.store"),
                ("DK + idx", "DQ + idx"),
                ("DV + idx", "DK + idx"),
                ("DQ + idx", "DQ + idx + D"),
                ("dv, rows[:, None] < T", "dv, rows[:, None] <= T"),
                ("rows < N)", "rows <= N)"),
            ]
        )

    def test_launch_and_storage(self):
        self.reject(
            [
                ("q.unbind(2)", "q.unbind(1)"),
                ("inputs = (q,)", "inputs = (q.clone(),)"),
                ("inputs[0].unbind(2)", "inputs[0].unbind(3)"),
                ("q.new_empty((b, t, h, d))", "q.new_empty((b, h, t, d))"),
                ("q.new_empty((b, h, t),", "q.new_empty((b, t, h),"),
                ("triton.cdiv(t, ctx.block)", "t // ctx.block"),
                ("ctx.block), b * h", "ctx.block), h"),
                ("(q, k, v, out, lse, t, d,", "(q, v, k, out, lse, t, d,"),
                ("triton.cdiv(n, 16)", "triton.cdiv(n, 32)"),
                ("(out, do, delta, n,", "(do, delta, out, n,"),
                ("packed_grad.unbind(2)", "packed_grad.unbind(1)"),
                ("for kv in (False, True)", "for kv in (False, False)"),
                ("*grads,", "*reversed(grads),"),
                ("lse.shape[-1],", "lse.shape[1],"),
                ("_Flash.apply(qkv, None, None)", "_Flash.apply(qkv, qkv, None)"),
                ("padded <= 2**31", "padded <= 2**32"),
                ("triton.cdiv(t, 64)", "triton.cdiv(t, 32)"),
                ("x.shape[0] * heads <= 65535", "heads <= 65535"),
                ("qkv.shape[2] != 3", "qkv.shape[2] != 2"),
            ]
        )

    def test_reduction_ownership(self):
        self.reject(
            [
                ("tl.sum(weights, 1)", "tl.sum(weights, 0)"),
                ("tl.max(scores, 1)", "tl.max(scores, 0)"),
                ("new_peak[:, None]", "new_peak[None, :]"),
                ("rescale[:, None]", "rescale[None, :]"),
                ("tl.dot(weights.to(v.dtype), v,", "tl.dot(v, weights.to(v.dtype),"),
                ("grad = tl.zeros((B, D)", "grad = tl.zeros((D, B)"),
                (
                    "tl.sum(out.to(tl.float32) * do.to(tl.float32), 1)",
                    "tl.sum(out.to(tl.float32) * do.to(tl.float32), 0)",
                ),
            ]
        )

    def test_joint_ownership(self):
        self.assertEqual(
            verify_source()["joint"],
            {
                "packed": True,
                "dtype": "bfloat16",
                "width": 32,
                "passes": ((True, True), (False, False)),
            },
        )
        first = "_backward(Q, K, V, L, Delta, DO, DQ, DK, DV, T, D, B, True, H, True)"
        second = "_backward(Q, K, V, L, Delta, DO, DQ, DK, DV, T, D, B, False, H)"
        self.reject(
            [
                (first, second),
                (second, first),
                (second, "pass"),
                (first, first + "\n    " + first),
                ("T, D, B, True, H, True)", "T, D, B, False, H, True)"),
                ("T, D, B, False, H)", "T, D, B, True, H)"),
                ("T, D, B, True, H, True)", "T, D, B, True, H, False)"),
                (
                    "TRANSPOSE_KV: tl.constexpr = False",
                    "TRANSPOSE_KV: tl.constexpr = True",
                ),
                ("DO, DQ, DK, DV, T, D, B, True", "DO, DQ, DQ, DV, T, D, B, True"),
                ("_joint[ctx.grid]", "_joint[ctx.grid + (2,)]"),
                ("ctx.packed_heads and q.dtype", "ctx.packed_heads or q.dtype"),
                ("q.shape[-1] == 32", "q.shape[-1] == 64"),
            ]
        )

    def test_transposed_kv_axes(self):
        self.reject(
            [
                ("if TRANSPOSE_KV:", "if KV:"),
                ("tl.dot(k, tl.trans(q)", "tl.dot(q, tl.trans(k)"),
                ("i[None, :] < T", "i[:, None] < T"),
                ("i[None, :] >= j[:, None]", "i[None, :] > j[:, None]"),
                ("i[None, :] >= j[:, None]", "i[:, None] >= j[None, :]"),
                ("lse[None, :]", "lse[:, None]"),
                ("delta[None, :]", "delta[:, None]"),
                ("tl.dot(ds, q,", "tl.dot(tl.trans(ds), q,"),
            ]
        )

    def test_unsupported_operations_are_never_executed(self):
        self.reject(
            [
                ("@triton.jit", "@other.jit"),
                (
                    "import torch",
                    "raise RuntimeError('unexpected execution')\nimport torch",
                ),
                ("tl.exp(peak - new_peak)", "tl.load(O)"),
                ("tl.exp(peak - new_peak)", "(base := 0)"),
                ("tl.exp(peak - new_peak)", "tl.atomic_add(O, 1)"),
                (
                    "tl.store(DV + idx",
                    "tl.store(DV + idx, dv)\n        tl.store(DV + idx",
                ),
                ("base = head * T", "base = external(head, T)"),
                ("inputs = (q,)", "inputs = (q,)\n            q = v"),
            ]
        )
        for text in ("def broken(", self.text + "\n_flash_alias = _Flash", ""):
            with self.assertRaises(SourceError):
                verify_source(text)
