"""Tiled causal attention with online normalization and recomputed gradients."""

import torch
import triton
import triton.language as tl


@triton.jit
def _read(X, base, rows, T: tl.constexpr, D: tl.constexpr):
    offsets = (base + rows[:, None]) * D + tl.arange(0, D)[None, :]
    return tl.load(X + offsets, rows[:, None] < T, 0.0).to(tl.float32)


@triton.jit
def _forward(Q, K, V, O, L, T: tl.constexpr, D: tl.constexpr, B: tl.constexpr):
    base = tl.program_id(1) * T
    start = tl.program_id(0) * B
    i = start + tl.arange(0, B)
    q = _read(Q, base, i, T, D)
    peak = tl.full((B,), -float("inf"), tl.float32)
    mass = tl.zeros((B,), tl.float32)
    out = tl.zeros((B, D), tl.float32)
    for pos in range(0, start + B, B):
        j = pos + tl.arange(0, B)
        k = _read(K, base, j, T, D)
        v = _read(V, base, j, T, D)
        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * (D**-0.5)
        scores = tl.where(i[:, None] >= j[None, :], scores, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(scores, 1))
        rescale = tl.exp(peak - new_peak)
        weights = tl.exp(scores - new_peak[:, None])
        mass = mass * rescale + tl.sum(weights, 1)
        out = out * rescale[:, None] + tl.dot(weights, v, input_precision="ieee")
        peak = new_peak
    idx = (base + i[:, None]) * D + tl.arange(0, D)[None, :]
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
):
    # Each program owns its output rows. Two traversals avoid atomic adds.
    base = tl.program_id(1) * T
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
        q = _read(Q, base, i, T, D)
        k = _read(K, base, j, T, D)
        v = _read(V, base, j, T, D)
        do = _read(DO, base, i, T, D)
        lse = tl.load(L + base + i, i < T, 0.0)
        delta = tl.load(Delta + base + i, i < T, 0.0)
        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * (D**-0.5)
        valid = (i[:, None] < T) & (i[:, None] >= j[None, :])
        p = tl.where(valid, tl.exp(scores - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        ds = p * (dp - delta[:, None]) * (D**-0.5)
        if KV:
            grad += tl.dot(tl.trans(ds), q, input_precision="ieee")
            dv += tl.dot(tl.trans(p), do, input_precision="ieee")
        else:
            grad += tl.dot(ds, k, input_precision="ieee")
    idx = (base + rows[:, None]) * D + tl.arange(0, D)[None, :]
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
    tl.store(Delta + rows, tl.sum(out * do, 1), rows < N)


class _Flash(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        b, h, t, d = q.shape
        out = torch.empty_like(q)
        lse = q.new_empty((b, h, t))
        # The D=32 tuning study used eight batch-head pairs.
        ctx.block = 64 if d == 32 and t >= 512 else 32
        ctx.grid = (triton.cdiv(t, ctx.block), b * h)
        with torch.cuda.device(q.device):
            _forward[ctx.grid](q, k, v, out, lse, t, d, ctx.block)
        ctx.save_for_backward(q, k, v, out, lse)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        q, k, v, out, lse = ctx.saved_tensors
        with torch.cuda.device(q.device):
            do = grad.contiguous()
            delta = torch.empty_like(lse)
            n = lse.numel()
            _delta[(triton.cdiv(n, 16),)](out, do, delta, n, q.shape[-1])
            grads = tuple(torch.empty_like(x) for x in (q, k, v))
            for kv in (False, True):
                _backward[ctx.grid](
                    q,
                    k,
                    v,
                    lse,
                    delta,
                    do,
                    *grads,
                    *q.shape[-2:],
                    ctx.block,
                    kv,
                    num_stages=1,
                )
        return grads


def attention(q, k, v):
    if (
        q.ndim != 4
        or q.shape[-1] not in (16, 32, 64, 128)
        or not 0 < q.numel() < 2**31 - 4096
        or q.shape[0] * q.shape[1] > 65535
        or any(
            x.shape != q.shape
            or not x.is_cuda
            or x.device != q.device
            or x.dtype != torch.float32
            or not x.is_contiguous()
            for x in (q, k, v)
        )
    ):
        raise ValueError("Expected matching contiguous CUDA FP32 [B,H,T,D], D=16/32/64/128")
    return _Flash.apply(q, k, v)
