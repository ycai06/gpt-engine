"""Thin ABI boundary. The kernels share PyTorch storage and its current stream."""

import ctypes as ct
from functools import cache
from pathlib import Path

import torch

P, I, F = ct.c_void_p, ct.c_int, ct.c_float


@cache
def library():
    path = Path(__file__).resolve().parents[1] / "build/libforward.so"
    if not path.exists():
        raise RuntimeError("Build the CUDA kernels with ./build.sh")
    lib = ct.CDLL(str(path))
    for name, args in {
        "launch_norm_grad": [P, P, P, P, P, I, I, F, P],
        "launch_probs": [P, P, I, I, F, P],
        "launch_score_grad": [P, P, P, I, I, F, P],
        "launch_gelu_grad": [P, P, P, I, P],
        "launch_norm": [P, P, P, P, I, I, F, P],
        "launch_gelu": [P, P, I, P],
        "launch_attention": [P, P, P, P, I, I, I, P],
    }.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, I
    return lib


def launch(name, tensors, sizes):
    x = tensors[0]
    for t in tensors:
        if not (
            t.is_cuda
            and t.device == x.device
            and t.dtype == torch.float32
            and t.is_contiguous()
            and 0 < t.numel() < 2**31 - 255
        ):
            raise ValueError("Kernels require contiguous nonempty FP32 CUDA tensors on one device")
        if torch.is_grad_enabled() and t.requires_grad:
            raise RuntimeError("CUDA forward requires torch.no_grad() or inference_mode()")
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream(x.device)
        code = getattr(library(), name)(
            *[t.data_ptr() for t in tensors], *sizes, stream.cuda_stream
        )
        if code:
            raise RuntimeError(f"{name} CUDA launch failed ({code})")
        for t in tensors:
            t.record_stream(stream)


def norm(x, layer):
    width = x.shape[-1]
    if layer.weight.shape != (width,) or layer.bias.shape != (width,):
        raise ValueError("LayerNorm parameter shape mismatch")
    return Norm.apply(x, layer.weight, layer.bias, layer.eps)


def _gelu(x):
    out = torch.empty_like(x)
    launch("launch_gelu", [x, out], [x.numel()])
    return out


def _attention(q, k, v):
    if not (q.shape == k.shape == v.shape and q.ndim == 4 and 0 < q.shape[-1] <= 128):
        raise ValueError("Expected matching [B,H,T,D] tensors with head width <=128")
    b, h, t, d = q.shape
    out = torch.empty_like(q)
    launch("launch_attention", [q, k, v, out], [b * h * t, t, d])
    return out


class Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        ctx.save_for_backward(x, weight)
        ctx.eps = eps
        out = torch.empty_like(x)
        width = x.shape[-1]
        launch("launch_norm", [x, weight, bias, out], [x.numel() // width, width, eps])
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        width = x.shape[-1]
        dy = grad.contiguous()
        dx, contributions = torch.empty_like(x), torch.empty_like(x)
        launch(
            "launch_norm_grad",
            [x, weight, dy, dx, contributions],
            [x.numel() // width, width, ctx.eps],
        )
        return dx, contributions.reshape(-1, width).sum(0), dy.reshape(-1, width).sum(0), None


class Gelu(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return _gelu(x)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        dx = torch.empty_like(x)
        launch("launch_gelu_grad", [x, grad.contiguous(), dx], [x.numel()])
        return dx


def probabilities(q, k):
    scores = q @ k.transpose(-2, -1)
    time, width = q.shape[-2:]
    p = torch.empty_like(scores)
    launch("launch_probs", [scores, p], [scores.numel() // time, time, width**-0.5])
    return p


class Attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        ctx.save_for_backward(q, k, v)
        return _attention(q, k, v)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        q, k, v = ctx.saved_tensors
        p = probabilities(q, k)
        return attention_grads(q, k, v, p, grad)


gelu = Gelu.apply
attention = Attention.apply


def attention_grads(q, k, v, p, grad):
    dp = grad @ v.transpose(-2, -1)
    ds = torch.empty_like(p)
    time, width = q.shape[-2:]
    launch("launch_score_grad", [p, dp, ds], [p.numel() // time, time, width**-0.5])
    return ds @ k, ds.transpose(-2, -1) @ q, p.transpose(-2, -1) @ grad


class CachedAttention(torch.autograd.Function):
    """Use library GEMMs and retain masked probabilities for the backward pass."""

    @staticmethod
    def forward(ctx, q, k, v):
        p = probabilities(q, k)
        ctx.save_for_backward(q, k, v, p)
        return p @ v

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        q, k, v, p = ctx.saved_tensors
        return attention_grads(q, k, v, p, grad)
