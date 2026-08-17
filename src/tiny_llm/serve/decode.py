import torch
from torch import Tensor

from tiny_llm.model.gpt import GPT, LayerCache


def sample_next(
    logits: Tensor,
    temperature: float,
    generator: torch.Generator | None = None,
) -> Tensor:
    """logits is (batch, vocab). temperature 0 means greedy."""
    if temperature == 0.0:
        return logits.argmax(dim=-1)
    probs = torch.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


@torch.no_grad()
def generate_naive(
    model: GPT,
    prompt: Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    seed: int | None = None,
) -> Tensor:
    """Full recompute decode. The reference the cached path must match."""
    model.eval()
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    tokens = prompt.clone()
    for _ in range(max_new_tokens):
        logits, _ = model(tokens)
        nxt = sample_next(logits[:, -1], temperature, generator)
        tokens = torch.cat((tokens, nxt.unsqueeze(-1)), dim=1)
    return tokens


@torch.no_grad()
def generate_cached(
    model: GPT,
    prompt: Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
    seed: int | None = None,
) -> Tensor:
    """Incremental decode: prefill once, then one token at a time off the cache."""
    model.eval()
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    logits, caches = model(prompt)
    tokens = prompt.clone()
    for _ in range(max_new_tokens):
        nxt = sample_next(logits[:, -1], temperature, generator)
        tokens = torch.cat((tokens, nxt.unsqueeze(-1)), dim=1)
        logits, caches = model(nxt.unsqueeze(-1), caches)
    return tokens


def cache_length(caches: list[LayerCache]) -> int:
    return int(caches[0][0].shape[2])
