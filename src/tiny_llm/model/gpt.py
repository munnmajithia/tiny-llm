"""Decoder-only GPT: RMSNorm, RoPE, SwiGLU, tied embeddings.

Attention takes an optional per-layer KV cache so the serve path can decode
incrementally through the same code that runs the full forward.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tiny_llm.model.config import ModelConfig

# per layer: (k, v), each (batch, heads, past_len, head_dim)
LayerKV = tuple[Tensor, Tensor]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def rope_tables(cfg: ModelConfig) -> tuple[Tensor, Tensor]:
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2).float() / cfg.head_dim))
    pos = torch.arange(cfg.max_seq_len).float()
    ang = torch.outer(pos, inv)  # (max_seq_len, head_dim/2)
    return ang.cos(), ang.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor, offset: int) -> Tensor:
    # x: (batch, heads, t, head_dim), rotate pairs at absolute positions offset..offset+t
    t = x.shape[2]
    c = cos[offset : offset + t].unsqueeze(0).unsqueeze(0)
    s = sin[offset : offset + t].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)

    def forward(
        self, x: Tensor, cos: Tensor, sin: Tensor, kv: LayerKV | None
    ) -> tuple[Tensor, LayerKV]:
        b, t, d = x.shape
        h, hd = self.cfg.n_heads, self.cfg.head_dim
        q = self.wq(x).view(b, t, h, hd).transpose(1, 2)
        k = self.wk(x).view(b, t, h, hd).transpose(1, 2)
        v = self.wv(x).view(b, t, h, hd).transpose(1, 2)
        offset = 0 if kv is None else kv[0].shape[2]
        q = apply_rope(q, cos, sin, offset)
        k = apply_rope(k, cos, sin, offset)
        if kv is not None:
            k = torch.cat([kv[0], k], dim=2)
            v = torch.cat([kv[1], v], dim=2)
        # query i may see keys up to absolute position offset + i
        mask = torch.ones(t, k.shape[2], dtype=torch.bool, device=x.device).tril(diagonal=offset)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        return self.wo(y), (k, v)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
        return out


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm_attn = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.norm_mlp = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(
        self, x: Tensor, cos: Tensor, sin: Tensor, kv: LayerKV | None
    ) -> tuple[Tensor, LayerKV]:
        a, new_kv = self.attn(self.norm_attn(x), cos, sin, kv)
        x = x + a
        x = x + self.mlp(self.norm_mlp(x))
        return x, new_kv


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm_out = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # tied
        cos, sin = rope_tables(cfg)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        # default embedding init is N(0,1), way too hot with tied logits
        if isinstance(module, nn.Linear | nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: Tensor, caches: list[LayerKV] | None = None
    ) -> tuple[Tensor, list[LayerKV]]:
        """idx: (batch, t) int64. Returns logits (batch, t, vocab) and new caches."""
        x = self.tok_emb(idx)
        cos = self.rope_cos
        sin = self.rope_sin
        new_caches: list[LayerKV] = []
        for i, block in enumerate(self.blocks):
            kv = caches[i] if caches is not None else None
            x, new_kv = block(x, cos, sin, kv)
            new_caches.append(new_kv)
        return self.lm_head(self.norm_out(x)), new_caches

    def logits(self, idx: Tensor) -> Tensor:
        out, _ = self.forward(idx)
        return out
