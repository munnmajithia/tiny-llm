"""Decode paths: naive full recompute and incremental KV cache.

The naive path is the reference. The cached path must match it
token for token before any speed claim is ever made.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

from tiny_llm.model.gpt import GPT, LayerKV

Sampler = Callable[[Tensor], int]


def greedy() -> Sampler:
    def sample(logits: Tensor) -> int:
        return int(logits.argmax().item())

    return sample


def temperature(temp: float, seed: int) -> Sampler:
    g = torch.Generator().manual_seed(seed)

    def sample(logits: Tensor) -> int:
        probs = F.softmax(logits / temp, dim=-1)
        return int(torch.multinomial(probs, 1, generator=g).item())

    return sample


@torch.no_grad()
def decode_full(model: GPT, prompt: list[int], max_new_tokens: int, sampler: Sampler) -> list[int]:
    """Recomputes the whole sequence every step."""
    model.eval()
    ids = list(prompt)
    for _ in range(max_new_tokens):
        logits = model.logits(torch.tensor([ids], dtype=torch.int64))
        ids.append(sampler(logits[0, -1]))
    return ids


@torch.no_grad()
def decode_cached(
    model: GPT, prompt: list[int], max_new_tokens: int, sampler: Sampler
) -> list[int]:
    """Prefills the prompt once, then feeds one token at a time."""
    model.eval()
    ids = list(prompt)
    logits, caches = model(torch.tensor([ids], dtype=torch.int64))
    tok = sampler(logits[0, -1])
    ids.append(tok)
    for _ in range(max_new_tokens - 1):
        logits, caches = model(torch.tensor([[tok]], dtype=torch.int64), caches)
        tok = sampler(logits[0, -1])
        ids.append(tok)
    return ids


def cache_len(caches: list[LayerKV]) -> int:
    return int(caches[0][0].shape[2])
