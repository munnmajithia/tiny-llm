import torch
from torch import Tensor, nn

from tiny_llm.model.config import ModelConfig
from tiny_llm.model.layers import RMSNorm, RotaryEmbedding, SwiGLU

# per layer (k, v), each (batch, heads, cached_len, head_dim)
LayerCache = tuple[Tensor, Tensor]


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.rope = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)

    def forward(
        self, x: Tensor, cache: LayerCache | None = None
    ) -> tuple[Tensor, LayerCache]:
        b, t, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        offset = 0 if cache is None else cache[0].shape[2]
        q = self.rope(q, offset)
        k = self.rope(k, offset)
        if cache is not None:
            k = torch.cat((cache[0], k), dim=2)
            v = torch.cat((cache[1], v), dim=2)

        # with a cache the new queries sit at the end of the key axis, so
        # plain is_causal only lines up when there is no past
        att = nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=cache is None and t > 1
        )
        if cache is not None and t > 1:
            raise ValueError("cached forward takes one token at a time")
        y = att.transpose(1, 2).reshape(b, t, -1)
        out: Tensor = self.out(y)
        return out, (k, v)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg.d_model, cfg.d_ff)

    def forward(
        self, x: Tensor, cache: LayerCache | None = None
    ) -> tuple[Tensor, LayerCache]:
        att, new_cache = self.attn(self.attn_norm(x), cache)
        x = x + att
        x = x + self.mlp(self.mlp_norm(x))
        return x, new_cache


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.final_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear | nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, tokens: Tensor, caches: list[LayerCache] | None = None
    ) -> tuple[Tensor, list[LayerCache]]:
        x = self.embed(tokens)
        new_caches: list[LayerCache] = []
        for i, block in enumerate(self.blocks):
            x, c = block(x, None if caches is None else caches[i])
            new_caches.append(c)
        logits: Tensor = self.lm_head(self.final_norm(x))
        return logits, new_caches

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
