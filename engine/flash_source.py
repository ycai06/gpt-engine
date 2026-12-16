"""Check the address and control-flow contract of engine/flash.py without importing it."""

import argparse
import ast
import hashlib
import json
from collections import Counter
from pathlib import Path

SOURCE = Path(__file__).with_name("flash.py")
_WIDTHS = (16, 32, 64, 128)
_BLOCKS = (32, 64)
_GRID_LIMIT = 65535
_DELTA_TILE = 16
_JOINT_WIDTH = 32
_JOINT_DTYPE = "bfloat16"
_LIMIT = 2**31
_MARGIN = 4096


class SourceError(ValueError):
    """A source operation violates the contract or is outside its supported subset."""


# Closed grammar for the supported Triton and host code. FORM_* marks expressions
# checked independently below. Pin reduction axes and tile shapes as well as stores:
# a lane can write to the right address but reduce across the wrong logical rows.
_TILE = """
    base, qbase, obase = _row_bases(T, H)
    qs: tl.constexpr = FORM_QS if H else 1
    os: tl.constexpr = FORM_OS if H else 1
    start = tl.program_id(0) * B
"""
_K = "T: tl.constexpr, D: tl.constexpr, B: tl.constexpr"
_H = "H: tl.constexpr = 0"
_MASK = "i[:, None] >= j[None, :]"
_KV_READS = """
        k = _read(K, qbase, j, T, D, qs)
        v = _read(V, qbase, j, T, D, qs)
"""
_KERNELS = f"""
import torch
import triton
import triton.language as tl

@triton.jit
def _row_bases(T: tl.constexpr, H: tl.constexpr):
    head = tl.program_id(1)
    base = FORM_BASE
    if H:
        batch_start = FORM_BATCH
        return base, FORM_QBASE, FORM_OBASE
    return base, base, base

@triton.jit
def _read(X, base, rows, T: tl.constexpr, D: tl.constexpr, stride: tl.constexpr = 1):
    offsets = FORM_READ
    return tl.load(X + offsets, rows[:, None] < T, 0.0)

@triton.jit
def _forward(Q, K, V, O, L, {_K}, {_H}):
{_TILE}
    i = start + tl.arange(0, B)
    q = _read(Q, qbase, i, T, D, qs)
    peak = tl.full((B,), -float("inf"), tl.float32)
    mass = tl.zeros((B,), tl.float32)
    out = tl.zeros((B,D), tl.float32)
    for pos in range(0, start + B, B):
        j = pos + tl.arange(0, B)
{_KV_READS}
        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * (D**-0.5)
        scores = tl.where({_MASK}, scores, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(scores,1))
        rescale = tl.exp(peak - new_peak)
        weights = tl.exp(scores - new_peak[:,None])
        mass = mass * rescale + tl.sum(weights,1)
        out = out * rescale[:,None] + tl.dot(weights.to(v.dtype), v, input_precision="ieee")
        peak = new_peak
    idx = FORM_OUTPUT
    tl.store(O + idx, out / mass[:, None], i[:, None] < T)
    tl.store(L + base + i, peak + tl.log(mass), i < T)

@triton.jit
def _backward(Q, K, V, L, Delta, DO, DQ, DK, DV, {_K}, KV: tl.constexpr, {_H},
              TRANSPOSE_KV: tl.constexpr = FORM_DEFAULT):
{_TILE}
    rows = start + tl.arange(0, B)
    grad = tl.zeros((B,D),tl.float32)
    dv = tl.zeros((B,D),tl.float32)
    lo = start if KV else 0
    hi = T if KV else start + B
    for pos in range(lo, hi, B):
        other = pos + tl.arange(0, B)
        i = other if KV else rows
        j = rows if KV else other
        q = _read(Q, qbase, i, T, D, qs)
{_KV_READS}
        do = _read(DO, obase, i, T, D, os)
        lse = tl.load(L + base + i, i < T, 0.0)
        delta = tl.load(Delta + obase + i * os, i < T, 0.0)
        if TRANSPOSE_KV:
            scores = tl.dot(k, tl.trans(q), input_precision="ieee") * (D**-0.5)
            valid = (i[None, :] < T) & (i[None, :] >= j[:, None])
            p = tl.where(valid, tl.exp(scores - lse[None, :]), 0.0)
            dp = tl.dot(v, tl.trans(do), input_precision="ieee")
            ds = (p * (dp - delta[None, :]) * (D**-0.5)).to(q.dtype)
            grad += tl.dot(ds, q, input_precision="ieee")
            dv += tl.dot(p.to(do.dtype), do, input_precision="ieee")
        else:
            scores = tl.dot(q, tl.trans(k), input_precision="ieee") * (D**-0.5)
            valid = (i[:, None] < T) & ({_MASK})
            p = tl.where(valid, tl.exp(scores - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v), input_precision="ieee")
            ds = p * (dp - delta[:, None]) * (D**-0.5)
            ds = ds.to(q.dtype)
            if KV:
                grad += tl.dot(tl.trans(ds), q, input_precision="ieee")
                dv += tl.dot(tl.trans(p.to(do.dtype)), do, input_precision="ieee")
            else:
                grad += tl.dot(ds, k, input_precision="ieee")
    idx = FORM_GRAD
    if KV:
        tl.store(DK + idx, grad, rows[:, None] < T)
        tl.store(DV + idx, dv, rows[:, None] < T)
    else:
        tl.store(DQ + idx, grad, rows[:, None] < T)

@triton.jit
def _delta(O, DO, Delta, N: tl.constexpr, D: tl.constexpr):
    rows = tl.program_id(0) * {_DELTA_TILE} + tl.arange(0, {_DELTA_TILE})
    out = _read(O, 0, rows, N, D)
    do = _read(DO, 0, rows, N, D)
    tl.store(Delta + rows, tl.sum(out.to(tl.float32) * do.to(tl.float32),1), rows < N)

@triton.jit
def _joint(Q,K,V,L,Delta,DO,DQ,DK,DV,{_K},H: tl.constexpr):
    _backward(Q,K,V,L,Delta,DO,DQ,DK,DV,T,D,B,FORM_FIRST,H,FORM_TRANSPOSE)
    _backward(Q,K,V,L,Delta,DO,DQ,DK,DV,T,D,B,FORM_SECOND,H)
"""

# Match the API through to the JIT call, including view origins and parameter order.
_HOST = f"""
class _Flash(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        if k is None:
            b, t, _, h, d = q.shape
            ctx.packed_heads = h
            inputs = (q,)
            q, k, v = q.unbind(2)
            out = q.new_empty((b,t,h,d))
        else:
            b, h, t, d = q.shape
            ctx.packed_heads = 0
            inputs = (q,k,v)
            out = torch.empty_like(q)
        lse = q.new_empty((b,h,t), dtype=torch.float32)
        ctx.block = {_BLOCKS[1]} if d == 32 and (t >= 512 or q.dtype == torch.bfloat16) else {_BLOCKS[0]}
        ctx.grid = (triton.cdiv(t, ctx.block), b*h)
        with torch.cuda.device(q.device):
            _forward[ctx.grid](q,k,v,out,lse,t,d,ctx.block,ctx.packed_heads)
        ctx.save_for_backward(*inputs,out,lse)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        *inputs, out, lse = (x.resolve_neg().contiguous() for x in ctx.saved_tensors)
        q,k,v = inputs[0].unbind(2) if ctx.packed_heads else inputs
        with torch.cuda.device(q.device):
            do = grad.resolve_neg().contiguous()
            delta = out.new_empty(out.shape[:-1], dtype=torch.float32)
            n = lse.numel()
            _delta[(triton.cdiv(n, {_DELTA_TILE}),)](out,do,delta,n,q.shape[-1])
            if ctx.packed_heads:
                b,t,h,d = q.shape
                packed_grad = q.new_empty((b,t,3,h,d))
                grads = packed_grad.unbind(2)
            else:
                grads = tuple(torch.empty_like(x) for x in (q,k,v))
            if ctx.packed_heads and q.dtype == torch.{_JOINT_DTYPE} and q.shape[-1] == {_JOINT_WIDTH}:
                _joint[ctx.grid](q,k,v,lse,delta,do,*grads,lse.shape[-1],
                    q.shape[-1],ctx.block,ctx.packed_heads,num_warps=4,num_stages=3)
            else:
                for kv in (False, True):
                    _backward[ctx.grid](q,k,v,lse,delta,do,*grads,lse.shape[-1],
                        q.shape[-1],ctx.block,kv,ctx.packed_heads,num_stages=1)
        return (packed_grad,None,None) if ctx.packed_heads else grads

def _supported(x, heads):
    t = x.shape[1] if x.ndim == 5 else x.shape[2]
    padded = x.shape[0] * heads * triton.cdiv(t,{max(_BLOCKS)}) * {max(_BLOCKS)} * x.shape[-1] * (3 if x.ndim == 5 else 1)
    return (x.is_cuda and padded <= 2**31 and x.dtype in (torch.float32,torch.bfloat16)
        and x.is_contiguous() and not x.is_neg() and x.shape[-1] in {_WIDTHS}
        and 0 < x.numel() < 2**31 - {_MARGIN} and x.shape[0] * heads <= {_GRID_LIMIT})

def attention(q,k,v):
    if (q.ndim != 4 or not _supported(q, q.shape[1]) or any(
        x.shape != q.shape or x.device != q.device or x.dtype != q.dtype
        or not x.is_contiguous() or x.is_neg() for x in (k,v))):
        raise ValueError(MESSAGE)
    return _Flash.apply(q,k,v)

def packed_attention(qkv):
    if qkv.ndim != 5 or qkv.shape[2] != 3 or not _supported(qkv,qkv.shape[3]):
        raise ValueError(MESSAGE)
    return _Flash.apply(qkv,None,None)
"""


def _fail(node, where, reason):
    raise SourceError(f"{where} line {getattr(node, 'lineno', '?')}: {reason}")


def _match(actual, contract, forms, where="module", parent=None):
    if isinstance(contract, ast.Name):
        if contract.id.startswith("FORM_"):
            forms[where, contract.id[5:]] = actual
            return
        if contract.id == "MESSAGE":
            if not isinstance(actual, ast.Constant) or not isinstance(
                actual.value, str
            ):
                _fail(actual, where, "expected a literal error message")
            return
    if type(actual) is not type(contract):
        _fail(
            parent,
            where,
            f"expected {type(contract).__name__}, found {type(actual).__name__}",
        )
    if isinstance(actual, ast.AST):
        if isinstance(actual, (ast.FunctionDef, ast.ClassDef)):
            where = actual.name
        for field, expected in ast.iter_fields(contract):
            _match(
                getattr(actual, field),
                expected,
                forms,
                where,
                actual if hasattr(actual, "lineno") else parent,
            )
    elif isinstance(actual, list):
        if len(actual) != len(contract):
            _fail(
                parent, where, f"expected {len(contract)} entries, found {len(actual)}"
            )
        for item, expected in zip(actual, contract):
            _match(item, expected, forms, where, parent)
    elif actual != contract:
        _fail(parent, where, f"expected {contract!r}, found {actual!r}")


def _terms(*products):
    """Represent a sum of products by the multiplicity of each sorted monomial."""
    return Counter(tuple(sorted(term.split())) for term in products)


def _polynomial(node, env, where):
    # Only positive factors and +/* are allowed. No cancellation or hidden divisors.
    key = ast.dump(node)
    if key in env:
        return env[key]
    if (
        isinstance(node, ast.Constant)
        and type(node.value) is int
        and 1 <= node.value <= 64
    ):
        return Counter({(): node.value})
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mult)):
        left = _polynomial(node.left, env, where)
        right = _polynomial(node.right, env, where)
        if isinstance(node.op, ast.Add):
            return left + right
        result = Counter()
        for a, ca in left.items():
            for b, cb in right.items():
                if len(a) + len(b) > 8 or len(result) > 32:
                    _fail(node, where, "address polynomial too large")
                result[tuple(sorted(a + b))] += ca * cb
        return result
    _fail(node, where, f"unsupported address term {ast.unparse(node)!r}")


def _addresses(forms):
    def verify(fn, field, symbols, want):
        expr = forms[fn, field]
        where = f"{fn}.{field}"
        atoms = {
            ast.dump(ast.parse(k, mode="eval").body): v for k, v in symbols.items()
        }
        actual = _polynomial(expr, atoms, where)
        if actual != want:
            _fail(expr, where, f"incorrect address polynomial in {ast.unparse(expr)!r}")
        return actual

    # Head-major normalizers use the linear batch-head coordinate. For packed
    # operands, n and h are quotient and remainder of that coordinate by H.
    dims = {k: _terms(k) for k in ("H", "T", "D")}
    base = verify(
        "_row_bases",
        "BASE",
        dict(dims, head=_terms("n H", "h")),
        _terms("n H T", "h T"),
    )
    batch = verify(
        "_row_bases", "BATCH", {**dims, "head // H": _terms("n")}, _terms("n T H")
    )
    split = {**dims, "batch_start": batch, "head % H": _terms("h")}
    qb = verify("_row_bases", "QBASE", split, _terms("n T H", "n T H", "n T H", "h"))
    ob = verify("_row_bases", "OBASE", split, _terms("n T H", "h"))
    col = {"tl.arange(0, D)[None, :]": _terms("d")}
    verify(
        "_read",
        "READ",
        {
            **col,
            "D": dims["D"],
            "base": _terms("origin"),
            "rows[:, None]": _terms("r"),
            "stride": _terms("s"),
        },
        _terms("origin D", "r s D", "d"),
    )
    for fn, field, row, origin, stride, mult, packed_base in (
        ("_forward", "OUTPUT", "i", "obase", "os", 1, ob),
        ("_backward", "GRAD", "rows", "qbase", "qs", 3, qb),
    ):
        qs = verify(fn, "QS", {"H": dims["H"]}, _terms("H", "H", "H"))
        os = verify(fn, "OS", {"H": dims["H"]}, _terms("H"))
        for packed in (False, True):
            env = {
                **col,
                "D": dims["D"],
                f"{row}[:, None]": _terms("r"),
                origin: packed_base if packed else base,
                stride: (qs if stride == "qs" else os) if packed else _terms(""),
            }
            if packed:
                # [(n*T+r)*slots*H+h]*D + d, relative to each unbound pointer.
                products = ("n T H D", "r H D") * mult
                expected = _terms(*products, "h D", "d")
            else:
                # [((n*H+h)*T+r)]*D + d
                expected = _terms("n H T D", "h T D", "r D", "d")
            verify(fn, field, env, expected)


def _joint_passes(forms):
    """Resolve the actual (KV, TRANSPOSE_KV) pairs, including the omitted argument."""

    def flag(fn, field):
        node = forms[fn, field]
        if not isinstance(node, ast.Constant) or type(node.value) is not bool:
            _fail(node, fn, "expected a literal boolean for a backward specialization")
        return node.value

    passes = (
        (flag("_joint", "FIRST"), flag("_joint", "TRANSPOSE")),
        (flag("_joint", "SECOND"), flag("_backward", "DEFAULT")),
    )
    if passes != ((True, True), (False, False)):
        _fail(
            forms["_joint", "FIRST"],
            "_joint",
            f"incorrect backward ownership/orientation {passes}",
        )
    return passes


def verify_source(source: str | None = None) -> dict:
    """Read the current implementation or check a caller-supplied source string."""
    if source is None:
        source = SOURCE.read_text(encoding="utf-8")
    if not isinstance(source, str):
        raise SourceError("expected Python source text")
    try:
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef))
                and ast.get_docstring(node) is not None
            ):
                node.body.pop(0)
        forms = {}
        _match(tree, ast.parse(_KERNELS + _HOST), forms)
        _addresses(forms)
    except (SyntaxError, RecursionError, UnicodeError) as exc:
        raise SourceError(f"unsupported source: {exc}") from exc
    return {
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "widths": _WIDTHS,
        "blocks": _BLOCKS,
        "grid_limit": _GRID_LIMIT,
        "numel_bound": _LIMIT - _MARGIN,
        "delta_tile": _DELTA_TILE,
        "joint": {
            "packed": True,
            "dtype": _JOINT_DTYPE,
            "width": _JOINT_WIDTH,
            "passes": _joint_passes(forms),
        },
        "pad_multiple": max(_BLOCKS),
        "padded_limit": _LIMIT,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=SOURCE)
    args = parser.parse_args()
    try:
        print(
            json.dumps(verify_source(args.source.read_text(encoding="utf-8")), indent=2)
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
