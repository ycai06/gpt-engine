"""Tiled causal attention with online normalization and recomputed gradients."""

import torch
import triton
import triton.language as tl


@triton.jit
def _row_bases(T: tl.constexpr, H: tl.constexpr):
    # Log normalizers are always [batch, head, time]. In packed mode (H > 0),
    # Q/K/V use [batch, time, 3, head, width] and O uses [batch, time, head, width].
    head = tl.program_id(1)
    base = head * T
    if H:
        batch_start = (head // H) * T * H
        return base, 3 * batch_start + head % H, batch_start + head % H
    return base, base, base


@triton.jit
def _read(X, base, rows, T: tl.constexpr, D: tl.constexpr, stride: tl.constexpr = 1):
    offsets = (base + rows[:, None] * stride) * D + tl.arange(0, D)[None, :]
    return tl.load(X + offsets, rows[:, None] < T, 0.0)


@triton.jit
def _forward(Q, K, V, O, L, T: tl.constexpr, D: tl.constexpr, B: tl.constexpr, H: tl.constexpr = 0):
    base, qbase, obase = _row_bases(T, H)
    qs: tl.constexpr = 3 * H if H else 1
    os: tl.constexpr = H if H else 1
    start = tl.program_id(0) * B
    i = start + tl.arange(0, B)
    q = _read(Q, qbase, i, T, D, qs)
    peak = tl.full((B,), -float("inf"), tl.float32)
    mass = tl.zeros((B,), tl.float32)
    out = tl.zeros((B, D), tl.float32)
    for pos in range(0, start + B, B):
        j = pos + tl.arange(0, B)
        k = _read(K, qbase, j, T, D, qs)
        v = _read(V, qbase, j, T, D, qs)
        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * (D**-0.5)
        scores = tl.where(i[:, None] >= j[None, :], scores, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(scores, 1))
        rescale = tl.exp(peak - new_peak)
        weights = tl.exp(scores - new_peak[:, None])
        mass = mass * rescale + tl.sum(weights, 1)
        out = out * rescale[:, None] + tl.dot(weights.to(v.dtype), v, input_precision="ieee")
        peak = new_peak
    idx = (obase + i[:, None] * os) * D + tl.arange(0, D)[None, :]
    tl.store(O + idx, out / mass[:, None], i[:, None] < T)
    tl.store(L + base + i, peak + tl.log(mass), i < T)


@triton.jit
def _backward(
    Q,
    K,
    V,
    L,
    Delta,
    DO,
    DQ,
    DK,
    DV,
    T: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    KV: tl.constexpr,
    H: tl.constexpr = 0,
    TRANSPOSE_KV: tl.constexpr = False,
):
    # Each program owns its output rows. Two traversals avoid atomic adds.
    base, qbase, obase = _row_bases(T, H)
    qs: tl.constexpr = 3 * H if H else 1
    os: tl.constexpr = H if H else 1
    start = tl.program_id(0) * B
    rows = start + tl.arange(0, B)
    grad = tl.zeros((B, D), tl.float32)
    dv = tl.zeros((B, D), tl.float32)
    lo = start if KV else 0
    hi = T if KV else start + B
    for pos in range(lo, hi, B):
        other = pos + tl.arange(0, B)
        i = other if KV else rows
        j = rows if KV else other
        q = _read(Q, qbase, i, T, D, qs)
        k = _read(K, qbase, j, T, D, qs)
        v = _read(V, qbase, j, T, D, qs)
        do = _read(DO, obase, i, T, D, os)
        lse = tl.load(L + base + i, i < T, 0.0)
        delta = tl.load(Delta + obase + i * os, i < T, 0.0)
        # Orient the key/value tile as (key, query), avoiding two transposes.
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
            valid = (i[:, None] < T) & (i[:, None] >= j[None, :])
            p = tl.where(valid, tl.exp(scores - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v), input_precision="ieee")
            ds = p * (dp - delta[:, None]) * (D**-0.5)
            ds = ds.to(q.dtype)
            if KV:
                grad += tl.dot(tl.trans(ds), q, input_precision="ieee")
                dv += tl.dot(tl.trans(p.to(do.dtype)), do, input_precision="ieee")
            else:
                grad += tl.dot(ds, k, input_precision="ieee")
    idx = (qbase + rows[:, None] * qs) * D + tl.arange(0, D)[None, :]
    if KV:
        tl.store(DK + idx, grad, rows[:, None] < T)
        tl.store(DV + idx, dv, rows[:, None] < T)
    else:
        tl.store(DQ + idx, grad, rows[:, None] < T)


@triton.jit
def _delta(O, DO, Delta, N: tl.constexpr, D: tl.constexpr):
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    out = _read(O, 0, rows, N, D)
    do = _read(DO, 0, rows, N, D)
    tl.store(Delta + rows, tl.sum(out.to(tl.float32) * do.to(tl.float32), 1), rows < N)


@triton.jit
def _joint(
    Q,
    K,
    V,
    L,
    Delta,
    DO,
    DQ,
    DK,
    DV,
    T: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
):
    # KV visits the suffix, Q visits the prefix. Combined work is uniform.
    _backward(Q, K, V, L, Delta, DO, DQ, DK, DV, T, D, B, True, H, True)
    _backward(Q, K, V, L, Delta, DO, DQ, DK, DV, T, D, B, False, H)


class _Flash(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        if k is None:
            b, t, _, h, d = q.shape
            ctx.packed_heads = h
            # Saved-tensor hooks may materialize views with different strides.
            # Retain the whole projection so backward can reconstruct the exact layout.
            inputs = (q,)
            q, k, v = q.unbind(2)
            out = q.new_empty((b, t, h, d))
        else:
            b, h, t, d = q.shape
            ctx.packed_heads = 0
            inputs = (q, k, v)
            out = torch.empty_like(q)
        lse = q.new_empty((b, h, t), dtype=torch.float32)
        # The D=32 tuning study used eight batch-head pairs.
        ctx.block = 64 if d == 32 and (t >= 512 or q.dtype == torch.bfloat16) else 32
        ctx.grid = (triton.cdiv(t, ctx.block), b * h)
        with torch.cuda.device(q.device):
            _forward[ctx.grid](q, k, v, out, lse, t, d, ctx.block, ctx.packed_heads)
        ctx.save_for_backward(*inputs, out, lse)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        *inputs, out, lse = (x.resolve_neg().contiguous() for x in ctx.saved_tensors)
        q, k, v = inputs[0].unbind(2) if ctx.packed_heads else inputs
        with torch.cuda.device(q.device):
            do = grad.resolve_neg().contiguous()
            # Delta follows O's physical row order, unlike the head-major LSE.
            delta = out.new_empty(out.shape[:-1], dtype=torch.float32)
            n = lse.numel()
            _delta[(triton.cdiv(n, 16),)](out, do, delta, n, q.shape[-1])
            if ctx.packed_heads:
                b, t, h, d = q.shape
                packed_grad = q.new_empty((b, t, 3, h, d))
                grads = packed_grad.unbind(2)
            else:
                grads = tuple(torch.empty_like(x) for x in (q, k, v))
            if ctx.packed_heads and q.dtype == torch.bfloat16 and q.shape[-1] == 32:
                _joint[ctx.grid](
                    q,
                    k,
                    v,
                    lse,
                    delta,
                    do,
                    *grads,
                    lse.shape[-1],
                    q.shape[-1],
                    ctx.block,
                    ctx.packed_heads,
                    num_warps=4,
                    num_stages=3,
                )
            else:
                for kv in (False, True):
                    _backward[ctx.grid](
                        q,
                        k,
                        v,
                        lse,
                        delta,
                        do,
                        *grads,
                        lse.shape[-1],
                        q.shape[-1],
                        ctx.block,
                        kv,
                        ctx.packed_heads,
                        num_stages=1,
                    )
        return (packed_grad, None, None) if ctx.packed_heads else grads


def _supported(x, heads):
    # Launch one grid row per batch/head pair and use signed 32-bit element offsets.
    # Masked tail lanes still evaluate offsets. Bound a fully padded launch
    # even when the last physical row is earlier and its lanes never load.
    t = x.shape[1] if x.ndim == 5 else x.shape[2]
    padded = x.shape[0] * heads * triton.cdiv(t, 64) * 64 * x.shape[-1] * (3 if x.ndim == 5 else 1)
    return (
        x.is_cuda
        and padded <= 2**31
        and x.dtype in (torch.float32, torch.bfloat16)
        and x.is_contiguous()
        and not x.is_neg()
        and x.shape[-1] in (16, 32, 64, 128)
        and 0 < x.numel() < 2**31 - 4096
        and x.shape[0] * heads <= 65535
    )


def attention(q, k, v):
    """Causal attention on three [batch, heads, time, width] tensors."""
    if (
        q.ndim != 4
        or not _supported(q, q.shape[1])
        or any(
            x.shape != q.shape
            or x.device != q.device
            or x.dtype != q.dtype
            or not x.is_contiguous()
            or x.is_neg()
            for x in (k, v)
        )
    ):
        raise ValueError("Expected matching contiguous CUDA FP32 or BF16 [B,H,T,D], D=16/32/64/128")
    return _Flash.apply(q, k, v)


def packed_attention(qkv):
    """Map contiguous [B,T,3,H,D] to [B,T,H,D] without copying the Q/K/V slices."""
    if qkv.ndim != 5 or qkv.shape[2] != 3 or not _supported(qkv, qkv.shape[3]):
        raise ValueError("Expected contiguous CUDA FP32 or BF16 [B,T,3,H,D], D=16/32/64/128")
    return _Flash.apply(qkv, None, None)
