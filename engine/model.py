import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from . import ops


@dataclass(frozen=True)
class Config:
    width: int = 128
    heads: int = 4
    layers: int = 4
    context: int = 256

    def __post_init__(self):
        if min(self.width, self.heads, self.layers, self.context) < 1 or self.width % self.heads:
            raise ValueError("Positive dimensions required and width must be divisible by heads")


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        w = cfg.width
        self.norm1, self.norm2 = nn.LayerNorm(w), nn.LayerNorm(w)
        self.qkv, self.proj = nn.Linear(w, 3 * w), nn.Linear(w, w)
        self.up, self.down = nn.Linear(w, 4 * w), nn.Linear(4 * w, w)


_DEFAULT_CONFIG = Config()


class GPT(nn.Module):
    def __init__(self, cfg=_DEFAULT_CONFIG):
        super().__init__()
        self.cfg = cfg
        self.tokens, self.positions = (
            nn.Embedding(256, cfg.width),
            nn.Embedding(cfg.context, cfg.width),
        )
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.final_norm = nn.LayerNorm(cfg.width)
        self.head = nn.Linear(cfg.width, 256, bias=False)

    def forward(self, ids, *, backend="reference", trace=None):
        b, t = ids.shape
        if not 0 < t <= self.cfg.context or b < 1:
            raise ValueError("Invalid batch size or sequence exceeds model context")
        if backend not in (
            "reference",
            "cuda",
            "cuda-cached",
            "flash",
            "sdpa",
            "flash-packed",
            "sdpa-packed",
        ):
            raise ValueError("Unknown backend")
        if backend in ("flash", "flash-packed") and not ids.is_cuda:
            raise ValueError("Flash attention requires CUDA input")
        custom = backend in ("cuda", "cuda-cached")

        def tap(label, value):
            if trace is not None:
                trace(label, value)
            return value

        def norm(x, module):
            return ops.norm(x, module) if custom else module(x)

        x = tap("embedding", self.tokens(ids) + self.positions(torch.arange(t, device=ids.device)))
        for i, block in enumerate(self.blocks):
            prefix = f"block.{i}."

            def record(label, value, prefix=prefix):
                return tap(prefix + label, value)

            n = record("norm1", norm(x, block.norm1))
            packed = record("qkv", block.qkv(n))
            qkv = packed.view(b, t, 3, self.cfg.heads, -1)
            if backend == "flash-packed":
                from .flash import packed_attention

                attended = packed_attention(qkv).transpose(1, 2)
            else:
                q, k, v = (p.transpose(1, 2) for p in qkv.unbind(2))
                if backend != "sdpa-packed":
                    q, k, v = (p.contiguous() for p in (q, k, v))
                if backend == "flash":
                    from .flash import attention

                    attended = attention(q, k, v)
                elif backend in ("sdpa", "sdpa-packed"):
                    attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                elif backend == "cuda-cached":
                    attended = ops.CachedAttention.apply(q, k, v)
                elif custom:
                    attended = ops.attention(q, k, v)
                else:
                    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
                    mask = torch.ones(t, t, device=x.device, dtype=torch.bool).triu(1)
                    attended = scores.masked_fill(mask, -torch.inf).softmax(-1) @ v
            attended = record("causal_attention", attended)
            projected = record("attn_proj", block.proj(attended.transpose(1, 2).reshape(b, t, -1)))
            x = record("attn_residual", x + projected)
            n = record("norm2", norm(x, block.norm2))
            expanded = record("mlp_up", block.up(n))
            act = record("gelu", ops.gelu(expanded) if custom else F.gelu(expanded))
            x = record("mlp_residual", x + record("mlp_down", block.down(act)))
        return tap("logits", self.head(tap("final_norm", norm(x, self.final_norm))))
