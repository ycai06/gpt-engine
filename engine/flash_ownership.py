"""Concrete launch and address checks for flash.py, using only standard Python."""

from dataclasses import dataclass
from itertools import product


class OwnershipError(ValueError):
    """An offending concrete lane, row or pair was found."""


@dataclass(frozen=True)
class Shape:
    batch: int
    heads: int
    length: int
    width: int
    packed: bool = False
    bf16: bool = False

    @property
    def block(self):
        return 64 if self.width == 32 and (self.bf16 or self.length >= 512) else 32

    @property
    def joint(self):
        return self.packed and self.bf16 and self.width == 32

    @property
    def rows(self):
        return self.batch * self.heads * self.length

    @property
    def slots(self):
        return 3 if self.packed else 1


def _round_up(n, block):
    return (n + block - 1) // block * block


def offset_bounds(s):
    """Max raw element offsets including masked lanes, without allocating a tensor.

    Triton receives separate pointers to each packed slice. Its local Q/K/V offset
    excludes the slice displacement, which PyTorch has already added to the pointer.
    """
    b, h, t, d = s.batch, s.heads, s.length, s.width
    if min(b, h, t) <= 0 or d not in (16, 32, 64, 128):
        raise OwnershipError(f"invalid dimensions {s}")
    tail = _round_up(t, s.block) - t
    output_rows = (b * t + tail) * h if s.packed else s.rows + tail
    q_rows = 3 * output_rows - 2 * h if s.packed else output_rows
    return {
        "elements": s.rows * d * s.slots,
        "padded_elements": b * h * _round_up(t, 64) * d * s.slots,
        "qkv_local": q_rows * d - 1,
        "output": output_rows * d - 1,
        "lse": s.rows + tail - 1,
        "delta_read": _round_up(s.rows, 16) * d - 1,
    }


def check_bounds(s):
    bounds = offset_bounds(s)
    if s.batch * s.heads > 65535:
        raise OwnershipError(f"grid y exceeds 65535 for {s}")
    if bounds["elements"] >= 2**31 - 4096:
        raise OwnershipError(f"storage bound exceeded for {s}")
    if bounds["padded_elements"] > 2**31:
        raise OwnershipError(f"padded bound exceeded for {s}")
    for name in ("qkv_local", "output", "lse", "delta_read"):
        if not 0 <= bounds[name] < 2**31:
            raise OwnershipError(f"{name} offset {bounds[name]} exceeds int32 for {s}")
    return bounds


def _programs(s):
    for head in range(s.batch * s.heads):
        for start in range(0, s.length, s.block):
            yield head, start


def _tile_pairs(s, operation, start):
    """Yield query and key tile starts from the program's traversal direction."""
    if operation == "dkv":
        for query in range(start, s.length, s.block):
            yield query, start
    else:
        for key in range(0, start + s.block, s.block):
            yield start, key


def _addresses(s, head, lane):
    # Physical row indices. Index Q/K/V from each pointer with its own storage offset.
    base = head * s.length
    if s.packed:
        batch = (head // s.heads) * s.length * s.heads
        q = 3 * batch + head % s.heads + lane * 3 * s.heads
        o = batch + head % s.heads + lane * s.heads
        return base + lane, o, q, q + s.heads, q + 2 * s.heads
    return (base + lane,) * 5


def _reference(s, head, lane):
    # Independently flatten logical tensor coordinates, without program base arithmetic.
    b, h = divmod(head, s.heads)
    lse = (b * s.heads + h) * s.length + lane
    if not s.packed:
        return (lse,) * 5
    time = b * s.length + lane
    out = time * s.heads + h
    return lse, out, *((time * 3 + slot) * s.heads + h for slot in range(3))


def _mark(seen, name, address, witness):
    if not 0 <= address < len(seen):
        raise OwnershipError(f"{name} out of bounds at row {address}, {witness}")
    if seen[address]:
        raise OwnershipError(f"{name} duplicate writer at row {address}, {witness}")
    seen[address] = 1


def _live(lane, length):
    return lane < length


def _check_rows(s):
    # Each physical D-wide row maps to [row*D, row*D + D), with unit channel stride.
    # Packed gradients share one storage. Separate gradients have independent buffers.
    gradients = bytearray(3 * s.rows)
    marks = {"L": bytearray(s.rows), "O": bytearray(s.rows), "dQKV": gradients}
    limit = offset_bounds(s)
    for head, start in _programs(s):
        for lane in range(start, start + s.block):
            actual = _addresses(s, head, lane)
            # Masked lanes compute addresses too. Check before applying the store mask.
            lse, out, q, _, _ = actual
            if not (
                0 <= lse <= limit["lse"]
                and 0 <= (out + 1) * s.width - 1 <= limit["output"]
                and 0 <= (q + 1) * s.width - 1 <= limit["qkv_local"]
            ):
                raise OwnershipError(f"raw offset outside bounds at head={head} lane={lane}")
            if not _live(lane, s.length):
                continue
            expected = _reference(s, head, lane)
            witness = (head, start, lane)
            if actual != expected:
                raise OwnershipError(f"address mismatch at {witness}: {actual} != {expected}")
            lse, out, *grad = actual
            _mark(marks["L"], "L", lse, witness)
            _mark(marks["O"], "O", out, witness)
            for slot, row in enumerate(grad):
                physical = row if s.packed else slot * s.rows + row
                _mark(gradients, ("dQ", "dK", "dV")[slot], physical, witness)
    # The reduction indexes flattened O/dO rows and produces one scalar per row.
    delta = marks["Delta"] = bytearray(s.rows)
    for start in range(0, s.rows, 16):
        for lane in range(start, start + 16):
            if _live(lane, s.rows):
                _mark(delta, "Delta", lane, start)
    for name, seen in marks.items():
        if 0 in seen:
            raise OwnershipError(f"{name} missing writer at row {seen.index(0)}")


def _key_mask(s, i, k0):
    # j <= i clips both the diagonal tile and the final key tile.
    width = max(0, min(s.block, i - k0 + 1))
    return ((1 << width) - 1) << k0


def _query_mask(s, j, q0):
    # The transposed KV matrix has one row per key j and columns for j <= i < T.
    first = max(q0, j)
    last = min(q0 + s.block, s.length)
    return ((1 << max(0, last - first)) - 1) << first


def _visit(s, seen, operation, head, start, transposed=False):
    visits = 0
    for q0, k0 in _tile_pairs(s, operation, start):
        if (k0 if operation == "dkv" else q0) != start:
            raise OwnershipError(f"{operation} wrong owner at head={head} tile={start}")
        visits += 1
        row0 = k0 if transposed else q0
        for lane in range(row0, row0 + s.block):
            if transposed:
                bits = _query_mask(s, lane, q0)
                if lane >= s.length:
                    if bits:
                        raise OwnershipError(f"dkv active masked key j={lane}")
                    continue
            else:
                # Tail queries have masked stores in forward and masked p in backward.
                if lane >= s.length:
                    continue
                bits = _key_mask(s, lane, k0)
            row = head * s.length + lane
            overlap = seen[row] & bits
            if overlap:
                other = overlap.bit_length() - 1
                i, j = (other, lane) if transposed else (lane, other)
                raise OwnershipError(f"{operation} duplicate pair head={head} i={i} j={j}")
            seen[row] |= bits
    return visits


def _check_pair_sets(s, seen, operation, transposed=False):
    for row, actual in enumerate(seen):
        head, lane = divmod(row, s.length)
        expected = (1 << s.length) - (1 << lane) if transposed else (1 << (lane + 1)) - 1
        if actual != expected:
            other = (actual ^ expected).bit_length() - 1
            i, j = (other, lane) if transposed else (lane, other)
            raise OwnershipError(f"{operation} wrong pair set head={head} i={i} j={j}")


def _check_pairs(s, operation):
    # Overlap catches repeats even when a skipped pair would hide a count discrepancy.
    seen = [0] * s.rows
    for head, start in _programs(s):
        _visit(s, seen, operation, head, start)
    _check_pair_sets(s, seen, operation)


def _joint_phases(start):
    return (("dkv", start, True), ("dq", start, False))


def _check_joint(s):
    # Both phases run in one program. Their gradient storage is disjoint, while
    # diagonal pairs must be visited once in each phase, using different axes.
    seen = {"dkv": [0] * s.rows, "dq": [0] * s.rows}
    tiles = (s.length + s.block - 1) // s.block
    for head, start in _programs(s):
        visits = 0
        phases = []
        for operation, owner, transposed in _joint_phases(start):
            if operation not in seen or owner != start or transposed != (operation == "dkv"):
                raise OwnershipError(f"joint wrong owner or axes at head={head} tile={start}")
            phases.append(operation)
            visits += _visit(s, seen[operation], operation, head, owner, transposed)
        if phases != ["dkv", "dq"]:
            raise OwnershipError(f"joint phase mismatch at head={head} tile={start}")
        if visits != tiles + 1:
            raise OwnershipError(f"joint tile count {visits} at head={head} tile={start}")
    _check_pair_sets(s, seen["dkv"], "dkv", transposed=True)
    _check_pair_sets(s, seen["dq"], "dq")


def verify_case(s):
    """Check a finite case. Use check_bounds alone for very large launch shapes."""
    check_bounds(s)
    _check_rows(s)
    _check_pairs(s, "forward")
    if s.joint:
        _check_joint(s)
    else:
        _check_pairs(s, "dq")
        _check_pairs(s, "dkv")
    return s.rows * (s.length + 1) // 2


def cases():
    for (batch, heads), t, d, packed, bf16 in product(
        ((1, 1), (2, 3)),
        (1, 15, 16, 17, 31, 32, 33, 63, 64, 65),
        (16, 32, 64, 128),
        (False, True),
        (False, True),
    ):
        yield Shape(batch, heads, t, d, packed, bf16)
    for t, packed, bf16 in product(
        (127, 128, 129, 255, 256, 257, 511, 512, 513, 1024), (False, True), (False, True)
    ):
        yield Shape(2, 3, t, 32, packed, bf16)
    # Production sweeps and the remaining small cross-checks from layout_proof.
    # Keep the shape list independent of external solver packages.
    study = [(2048 // t, h, t, 32) for h, t in product((4, 8, 12), (256, 512, 1024))]
    extra = [(2, 4, 1, 16), (2, 4, 2, 32), (1, 3, 31, 128), (2, 5, 513, 32)]
    for dims, packed, bf16 in product(study + extra, (False, True), (False, True)):
        yield Shape(*dims, packed=packed, bf16=bf16)


def check():
    from .flash_source import verify_source

    source = verify_source()
    constants = {
        "widths": (16, 32, 64, 128),
        "blocks": (32, 64),
        "grid_limit": 65535,
        "numel_bound": 2**31 - 4096,
        "delta_tile": 16,
        "pad_multiple": 64,
        "padded_limit": 2**31,
        "joint": {
            "packed": True,
            "dtype": "bfloat16",
            "width": 32,
            "passes": ((True, True), (False, False)),
        },
    }
    for name, value in constants.items():
        if source[name] != value:
            raise OwnershipError(f"source disagrees on {name}")
    count = rows = pairs = 0
    for shape in cases():
        count += 1
        rows += shape.rows
        pairs += verify_case(shape)
    return {"cases": count, "rows": rows, "pairs_per_pass": pairs}


if __name__ == "__main__":
    print(check())
