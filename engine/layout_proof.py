"""Offline Tensor Layout Lab checks for the memory operations in engine.flash."""

import argparse
import gc
import json
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from importlib.util import find_spec
from itertools import combinations, product
from math import prod
from pathlib import Path

PIN = "ec2be261e609f02112d609866519f6f7f7571eb8"
MANIFEST = "a68d8f8de626e3b3ee70a0f0710b0afa9eeb6e1bb5f2ea5873595cf96ed489aa"
# B, H, T, D. Include a partial delta tile (B*H*T not divisible by 16).
QUICK = (
    (2, 4, 1, 16),
    (2, 4, 2, 32),
    (2, 3, 65, 64),
    (1, 3, 31, 128),
    (2, 5, 513, 32),
    (2, 12, 1024, 32),
)
STUDY = tuple((2048 // t, h, t, 32) for h, t in product((4, 8, 12), (256, 512, 1024)))


def lab_root():
    """Reject a different verifier or examples before constructing claims."""
    module = find_spec("layoutlab")
    if not module or not module.origin:
        raise ValueError(f"Set PYTHONPATH to Tensor Layout Lab checkout {PIN}")
    root = Path(module.origin).resolve().parents[1]
    manifest = (root / "MANIFEST.sha256").read_bytes()
    if sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError(f"Expected Tensor Layout Lab at {PIN}")
    for entry in manifest.decode().splitlines():
        digest, name = entry.split("  ", 1)
        if (
            name.startswith(("layoutlab/", "examples/qkv-"))
            and sha256((root / name).read_bytes()).hexdigest() != digest
        ):
            raise ValueError(f"Changed Lab file: {name}")
    return root


@dataclass(frozen=True)
class Case:
    b: int
    h: int
    t: int
    d: int
    packed: bool
    bf16: bool

    @property
    def block(self):
        return 64 if self.d == 32 and (self.t >= 512 or self.bf16) else 32

    @property
    def name(self):
        return f"b{self.b}-h{self.h}-t{self.t}-d{self.d}-{'packed' if self.packed else 'separate'}-{'bf16' if self.bf16 else 'fp32'}"


def ideal(s, field):
    """Reference storage, expressed as high-level dense views and logical transformations."""
    b, h, t, d = s.b, s.h, s.t, s.d
    # Delta producer traverses O and DO in physical order with no head axis.
    if field in ("delta-input", "delta-store"):
        shape = [b * h * t] + ([d] if field == "delta-input" else [])
        return {
            "shape": shape,
            "storage": "out" if field == "delta-input" else "delta",
            "ops": [{"op": "tile", "axis": 0, "size": 16}],
        }
    shape, ops = [b, h, t], []
    if s.packed and field != "lse":
        shape = [b, t, h]
        if field in ("q", "k", "v"):
            shape.insert(2, 3)
            ops.extend(
                [
                    {"op": "slice", "axis": 2, "start": "qkv".index(field), "step": 1, "count": 1},
                    {"op": "merge", "axis": 2},
                ]
            )
        ops.append({"op": "permute", "order": [0, 2, 1] + ([] if field == "delta" else [3])})
    if field not in ("lse", "delta"):
        shape.append(d)
    ops.extend([{"op": "merge", "axis": 0}, {"op": "tile", "axis": 1, "size": s.block}])
    return {
        "shape": shape,
        "storage": "qkv" if s.packed and field in ("q", "k", "v") else field,
        "ops": ops,
    }


def lowering(s, field):
    """Translate eager integer index calculations and predication to Lab's typed IR."""
    ins = []

    def constant(name, value):
        ins.append({"id": name, "op": "const", "value": value, "type": "i32"})

    def binary(name, op, a, b):
        ins.append({"id": name, "op": op, "a": a, "b": b})

    flat = field in ("delta-input", "delta-store")
    vector = field not in ("delta", "lse", "delta-store")
    qkv = field in ("q", "k", "v")
    interleaved = s.packed and not flat and field != "lse"
    tile = 16 if flat else s.block
    length = s.b * s.h * s.t if flat else s.t
    coords = ([] if flat else ["head"]) + ["pid", "lane"] + (["d"] if vector else [])
    for axis, name in enumerate(coords):
        ins.append({"id": name, "op": "coord", "axis": axis, "type": "i32"})
    constant("T", length)
    constant("tile", tile)
    binary("start", "mul", "pid", "tile")
    binary("row", "add", "start", "lane")
    binary("live", "lt", "row", "T")
    if flat:
        element = "row"
    elif interleaved:
        constant("H", s.h)
        binary("batch", "div", "head", "H")
        binary("h", "rem", "head", "H")
        binary("tokens", "mul", "batch", "T")
        binary("batch_start", "mul", "tokens", "H")
        if qkv:
            constant("three", 3)
            binary("packed_start", "mul", "three", "batch_start")
            binary("stride", "mul", "three", "H")
        binary("base", "add", "packed_start" if qkv else "batch_start", "h")
        binary("step", "mul", "row", "stride" if qkv else "H")
        binary("address", "add", "base", "step")
        element = "address"
    else:
        binary("base", "mul", "head", "T")
        binary("address", "add", "base", "row")
        element = "address"
    if vector:
        constant("D", s.d)
        binary("row_start", "mul", element, "D")
        binary("local", "add", "row_start", "d")
        element = "local"
        if qkv and s.packed:
            # unbind(2) supplies an already displaced pointer. Add back its displacement
            # only to compare with the ideal address relative to the whole allocation.
            constant("pointer", "qkv".index(field) * s.h * s.d)
            binary("absolute", "add", "local", "pointer")
            element = "absolute"
    geometry = (
        ([] if flat else [s.b * s.h])
        + [(length + tile - 1) // tile, tile]
        + ([s.d] if vector else [])
    )
    registers = [
        {"id": f"n{i}", "op": "const", "value": value, "type": "i32"}
        for i, value in enumerate(geometry)
    ]
    return {
        "check": "lowering",
        "layout": ideal(s, field),
        "geometry": {"instructions": registers, "shape": [r["id"] for r in registers]},
        "program": {"instructions": ins, "live": "live", "element": element},
    }


def causal(s, *, transposed=False, strict=False, mask_key=False):
    """Compare logical contributing pairs, with no materialized score matrix."""
    k = s.block
    blocks = (s.t + k - 1) // k
    reference = [
        {"op": "mask", "predicate": ["<=", ["idx", 1], ["idx", 0]]},
        {"op": "tile", "axis": 0, "size": k},
        {"op": "tile", "axis": 2, "size": k},
    ]
    if transposed:
        reference.append({"op": "permute", "order": [2, 3, 0, 1]})
    q, key = (2, 0) if transposed else (0, 2)
    i, j = (["+", ["*", k, ["idx", axis]], ["idx", axis + 1]] for axis in (q, key))
    # Forward gates the output store. Backward masks invalid queries directly.
    # In both paths, j <= i and i < T imply j < T.
    live = ["and", ["<", j if mask_key else i, s.t], ["<" if strict else "<=", j, i]]
    visited = ["<=", ["idx", key], ["idx", q]]
    return {
        "check": "equivalent",
        "left": {"shape": [s.t, s.t], "ops": reference},
        "right": {
            "shape": [blocks, k, blocks, k],
            "strides": [k, 1, k * s.t, s.t] if transposed else [k * s.t, s.t, k, 1],
            "ops": [{"op": "mask", "predicate": ["and", visited, live]}],
        },
    }


def access(s, field):
    layout = ideal(s, field)
    size = 4 if field in ("delta", "delta-store", "lse") else (2 if s.bf16 else 4)
    return {"view": layout, "element_bytes": size}


def partition(s):
    """Does each valid packed gradient cell have exactly one component writer?"""
    h, t, d, k = s.h, s.t, s.d, s.block
    target = {
        "shape": [s.b, t, 3, h, d],
        "storage": "qkv",
        "ops": [{"op": "permute", "order": [0, 3, 1, 2, 4]}, {"op": "tile", "axis": 2, "size": k}],
    }
    pieces = []
    row = ["+", ["*", k, ["idx", 2]], ["idx", 3]]
    for slot in range(3):
        # Axis 4 is the target component. Each unbound pointer has a constant
        # displacement instead of a stride on that axis.
        valid = ["and", ["<", row, t], ["=", ["idx", 4], slot]]
        pieces.append(
            {
                "shape": [s.b, h, (t + k - 1) // k, k, 3, d],
                "storage": "qkv",
                "strides": [t * 3 * h * d, d, k * 3 * h * d, 3 * h * d, 0, 1],
                "offset": slot * h * d,
                "ops": [{"op": "mask", "predicate": valid}],
            }
        )
    return {"check": "partition", "target": target, "pieces": pieces}


def obligations(s):
    """One address map can cover several loads and stores using the same indexing."""
    for field in ("q", "k", "v", "out", "lse", "delta", "delta-input", "delta-store"):
        yield f"{field}-address", lowering(s, field)
        desc = access(s, field)
        capacity = prod(desc["view"]["shape"]) * desc["element_bytes"]
        yield (
            f"{field}-bounds",
            {"check": "byte_bounds", "access": desc, "capacity_bytes": capacity},
        )
        if field not in ("delta", "delta-input"):
            yield f"{field}-owners", {"check": "byte_unique", "access": desc}
    if s.packed:
        yield "gradient-partition", partition(s)
        for a, b in combinations("qkv", 2):
            yield (
                f"{a}{b}-disjoint",
                {"check": "byte_disjoint", "left": access(s, a), "right": access(s, b)},
            )
    yield "causal", causal(s)
    if s.packed and s.bf16 and s.d == 32:
        yield "causal-kv-transposed", causal(s, transposed=True)


def envelope():
    """A true pitch A with P >= A positions considered, including masked lanes."""
    return {
        "check": "in_bounds",
        "parameters": {n: [1, None] for n in ("N", "A", "P")},
        "where": [["<=", "A", "P"], ["<=", ["*", "N", "P"], 2**31]],
        "layout": {"shape": ["N", "P"], "strides": ["A", 1]},
        "capacity": 2**31,
    }


def register(spec, name):
    return next(ins for ins in spec["program"]["instructions"] if ins["id"] == name)


def controls(root):
    """Reference fixtures, positive boundary cases and deliberately broken models."""
    for example, failure in (("qkv-correct", None), ("qkv-missing-three", "address mismatch")):
        yield example, json.loads((root / "examples" / f"{example}.json").read_text()), failure
    yield "padded-envelope", envelope(), None
    yield "near-limit", lowering(Case(1, 8, 2796159, 32, True, False), "q"), None
    yield (
        "old-guard",
        lowering(Case(1, 8, 2796197, 32, True, False), "q"),
        "signed arithmetic overflow",
    )
    mismatch = "lowered read mismatch"
    for length in (1, 2):
        spec = lowering(Case(2, 4, length, 32, True, False), "k")
        register(spec, "step")["b"] = "H"
        yield f"missing-three-t{length}", spec, None if length == 1 else mismatch

    s = Case(2, 3, 65, 32, True, True)
    spec = lowering(s, "v")
    register(spec, "pointer")["value"] = s.h * s.d
    yield "wrong-v-pointer", spec, mismatch
    spec = lowering(s, "delta")
    spec["program"]["instructions"].extend(
        [
            {"id": "major", "op": "mul", "a": "head", "b": "T"},
            {"id": "bad", "op": "add", "a": "major", "b": "row"},
        ]
    )
    spec["program"]["element"] = "bad"
    yield "head-major-delta", spec, mismatch
    for field in ("q", "out", "lse", "delta", "delta-input", "delta-store"):
        spec = lowering(s, field)
        register(spec, "live")["op"] = "le"
        yield f"tail-{field}", spec, mismatch
    spec = lowering(s, "out")
    spec["geometry"]["instructions"][1]["value"] = s.t // s.block
    yield "floor-grid", spec, "iteration shape mismatch"
    yield "missing-diagonal", causal(s, strict=True), "mask mismatch"
    yield "mask-key-not-query", causal(s, transposed=True, mask_key=True), "mask mismatch"
    spec = partition(s)
    spec["pieces"].pop()
    yield "missing-dv", spec, "target read has no owner"
    spec = partition(s)
    spec["pieces"].append(spec["pieces"][1])
    yield "duplicate-dk", spec, "target read has multiple owners"
    dv = access(s, "v")
    dv["view"]["ops"][0]["start"] = 1
    yield (
        "dv-overlaps-dk",
        {"check": "byte_disjoint", "left": access(s, "k"), "right": dv},
        "live byte intervals intersect",
    )
    dq = access(s, "q")
    dq["view"]["strides"] = [s.t * 3 * s.h * s.d, 0, s.h * s.d, s.d, 1]
    yield (
        "dq-zero-time-stride",
        {"check": "byte_unique", "access": dq},
        "live byte intervals intersect",
    )


@contextmanager
def _isolated_solver():
    """Make SMT serialization independent of other checks in this CLI process.

    Lab uses the implicit Z3 context and simplifies expressions before recording
    them. The pinned Z3Py has no public setter for that context. Scope this
    substitution to one call and never share this single-threaded CLI with
    concurrent Z3 users. No solver objects escape the call.
    """
    from z3 import z3

    previous = z3._main_ctx
    z3._main_ctx = z3.Context()
    try:
        yield
    finally:
        z3._main_ctx = previous


def _replay(path, spec, timeout_ms):
    from layoutlab.replay import replay
    from layoutlab.verify import Result

    if (path / "spec.json").read_text() != json.dumps(spec, indent=2) + "\n":
        raise ValueError(f"{path.name}: archived specification mismatch")
    try:
        audit = replay(path, timeout_ms=timeout_ms)
    except ValueError as exc:
        raise ValueError(f"{path.name}: {exc}") from exc
    if audit["replay"] != "verified":
        raise ValueError(f"{path.name}: inconclusive replay")
    record = json.loads((path / "result.json").read_text())
    return Result(audit["current_status"], record["reason"], record["witness"], audit["queries"])


def run(*, extended=False, timeout_ms=5000, evidence=None, replay_dir=None):
    from .flash_source import verify_source

    source = verify_source()
    expected = {
        "widths": (16, 32, 64, 128),
        "blocks": (32, 64),
        "delta_tile": 16,
        "pad_multiple": 64,
        "numel_bound": 2**31 - 4096,
        "grid_limit": 65535,
        "padded_limit": 2**31,
    }
    if any(source[k] != v for k, v in expected.items()):
        raise ValueError("flash.py launch constants differ from the solver model")
    root = lab_root()
    from importlib.metadata import version

    from layoutlab.evidence import save
    from layoutlab.oracle import replay_refutation
    from layoutlab.point import PointView
    from layoutlab.verify import verify

    if version("z3-solver") != "5.4.1.0":
        raise ValueError("Expected z3-solver==5.4.1.0")
    if replay_dir is not None and evidence is not None:
        raise ValueError("Select either evidence generation or replay")
    if evidence is not None:
        evidence.mkdir(parents=True, exist_ok=False)
    shapes = sorted(set(QUICK).union(STUDY if extended else ()))
    result = {
        "lab_revision": PIN,
        "source_sha256": source["source_sha256"],
        "z3_solver": version("z3-solver"),
        "extended": extended,
        "shapes_bhtd": shapes,
        "cases": 0,
        "proved": 0,
        "refuted": 0,
        "queries": 0,
        "negative_controls": {},
    }
    digest = sha256()

    seen = set()

    def check(name, spec, failure=None):
        if name in seen:
            raise ValueError(f"Duplicate obligation: {name}")
        seen.add(name)
        status = "refuted" if failure else "proved"
        with _isolated_solver():
            if replay_dir is None:
                answer = verify(spec, timeout_ms=timeout_ms)
                if evidence is not None:
                    save(evidence / name, spec, answer, timeout_ms)
            else:
                answer = _replay(replay_dir / name, spec, timeout_ms)
        # Cycles in Lab's compiled views can retain entire native contexts.
        if len(seen) % 16 == 0:
            gc.collect()
        if answer.status != status or (failure and answer.reason != failure):
            raise ValueError(
                f"{name}: expected {failure or status}, got {answer.status} "
                f"{answer.reason} {answer.witness}"
            )
        if failure:
            if not replay_refutation(spec, answer.witness):
                raise ValueError(f"{name}: counterexample failed concrete replay")
            result["negative_controls"][name] = {"reason": failure, "witness": answer.witness}
        result[status] += 1
        result["queries"] += len(answer.queries)
        digest.update(
            json.dumps([name, spec, status], sort_keys=True, separators=(",", ":")).encode()
        )

    for name, spec, failure in controls(root):
        check(name, spec, failure)
        if name == "qkv-missing-three":
            point = [0, 0, 1, 0]
            elements = [
                PointView(spec[side], {"B": 1, "T": 2}).read(point)[1] for side in ("left", "right")
            ]
            if elements != [512, 256]:
                raise ValueError("Expected K[1] to be replaced by V[0]")
            result["dec11"] = {"index_bhtd": point, "expected": elements[0], "actual": elements[1]}
    for dims, packed, bf16 in product(shapes, (False, True), (False, True)):
        s = Case(*dims, packed, bf16)
        for name, spec in obligations(s):
            check(f"{s.name}-{name}", spec)
        result["cases"] += 1
    if replay_dir is not None:
        if {p.name for p in replay_dir.iterdir()} != seen:
            raise ValueError("Unexpected archive entries")
        result["replayed"] = len(seen)
    result["specs_sha256"] = digest.hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true", help="Include all nine study shapes")
    parser.add_argument("--timeout-ms", type=int, default=5000, help="Limit per solver query")
    parser.add_argument("--evidence", type=Path, help="Fresh directory for Lab SMT archives")
    parser.add_argument("--replay", type=Path, help="Replay the complete Lab archive")
    parser.add_argument("--output", type=Path, help="Write JSON to this file instead of stdout")
    args = parser.parse_args()
    try:
        result = run(
            extended=args.extended,
            timeout_ms=args.timeout_ms,
            evidence=args.evidence,
            replay_dir=args.replay,
        )
        payload = json.dumps(result, indent=2) + "\n"
        if args.output:
            args.output.write_text(payload)
        else:
            print(payload, end="")
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
