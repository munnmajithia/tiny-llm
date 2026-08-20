"""The parity bar: cached decode is token-for-token identical to naive decode."""

import pytest
import torch

from tiny_llm.data.tokenizer import ByteTokenizer
from tiny_llm.model.config import FIXTURE
from tiny_llm.model.gpt import GPT
from tiny_llm.serve.decode import cache_len, decode_cached, decode_full, greedy, temperature

PROMPT_TEXT = "The dog ran after the ball and "
MAX_NEW = 32


def _model(seed: int) -> GPT:
    torch.manual_seed(seed)
    return GPT(FIXTURE).eval()


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("prompt_len", [1, 5, 17, 31])
def test_greedy_parity_across_seeds_and_prompt_lengths(seed: int, prompt_len: int) -> None:
    model = _model(seed)
    prompt = ByteTokenizer().encode(PROMPT_TEXT)[:prompt_len]
    full = decode_full(model, prompt, MAX_NEW, greedy())
    cached = decode_cached(model, prompt, MAX_NEW, greedy())
    assert full == cached
    assert len(full) == prompt_len + MAX_NEW
    assert full[:prompt_len] == prompt


@pytest.mark.parametrize("seed", [0, 1])
def test_temperature_parity(seed: int) -> None:
    model = _model(seed)
    prompt = ByteTokenizer().encode(PROMPT_TEXT)
    full = decode_full(model, prompt, MAX_NEW, temperature(0.8, seed=seed + 100))
    cached = decode_cached(model, prompt, MAX_NEW, temperature(0.8, seed=seed + 100))
    assert full == cached


def test_temperature_is_seed_deterministic() -> None:
    model = _model(0)
    prompt = ByteTokenizer().encode("Once ")
    a = decode_cached(model, prompt, MAX_NEW, temperature(1.0, seed=7))
    b = decode_cached(model, prompt, MAX_NEW, temperature(1.0, seed=7))
    c = decode_cached(model, prompt, MAX_NEW, temperature(1.0, seed=8))
    assert a == b
    assert a != c  # different seed, different continuation


def test_greedy_is_deterministic() -> None:
    model = _model(0)
    prompt = ByteTokenizer().encode("Once ")
    assert decode_cached(model, prompt, MAX_NEW, greedy()) == decode_cached(
        model, prompt, MAX_NEW, greedy()
    )


def test_cache_grows_one_token_per_step() -> None:
    model = _model(0)
    prompt = torch.tensor([[1, 2, 3]], dtype=torch.int64)
    with torch.no_grad():
        _, caches = model(prompt)
        assert cache_len(caches) == 3
        _, caches = model(torch.tensor([[4]], dtype=torch.int64), caches)
        assert cache_len(caches) == 4
