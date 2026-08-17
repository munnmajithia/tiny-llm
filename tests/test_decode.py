import pytest
import torch

from tiny_llm.data.corpus import FIXTURE_CORPUS, load_tokens, split_tokens
from tiny_llm.model.config import FIXTURE
from tiny_llm.model.gpt import GPT
from tiny_llm.serve.decode import cache_length, generate_cached, generate_naive
from tiny_llm.train.loop import TrainConfig, train


def fresh_model(seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    return GPT(FIXTURE)


@pytest.mark.parametrize("seed", [0, 1, 7])
@pytest.mark.parametrize("prompt_len", [1, 4, 17, 33])
def test_cached_decode_matches_naive_greedy(seed: int, prompt_len: int) -> None:
    model = fresh_model(seed)
    torch.manual_seed(seed + 100)
    prompt = torch.randint(0, FIXTURE.vocab_size, (1, prompt_len))
    naive = generate_naive(model, prompt, max_new_tokens=16)
    cached = generate_cached(model, prompt, max_new_tokens=16)
    assert torch.equal(naive, cached)


@pytest.mark.parametrize("seed", [0, 3])
def test_cached_decode_matches_naive_sampling(seed: int) -> None:
    model = fresh_model(seed)
    torch.manual_seed(seed + 200)
    prompt = torch.randint(0, FIXTURE.vocab_size, (1, 5))
    naive = generate_naive(model, prompt, 16, temperature=0.8, seed=seed)
    cached = generate_cached(model, prompt, 16, temperature=0.8, seed=seed)
    assert torch.equal(naive, cached)


def test_batched_cached_decode_matches_naive() -> None:
    model = fresh_model()
    torch.manual_seed(5)
    prompt = torch.randint(0, FIXTURE.vocab_size, (3, 9))
    assert torch.equal(
        generate_naive(model, prompt, 12), generate_cached(model, prompt, 12)
    )


def test_parity_holds_on_a_trained_model() -> None:
    model = fresh_model()
    train_tokens, val_tokens = split_tokens(load_tokens(FIXTURE_CORPUS))
    train(model, train_tokens, val_tokens, TrainConfig(steps=60, eval_every=60))
    prompt = load_tokens(FIXTURE_CORPUS)[:20].unsqueeze(0)
    assert torch.equal(
        generate_naive(model, prompt, 24), generate_cached(model, prompt, 24)
    )


def test_greedy_is_deterministic() -> None:
    model = fresh_model()
    prompt = torch.randint(0, FIXTURE.vocab_size, (1, 6))
    a = generate_cached(model, prompt, 10)
    b = generate_cached(model, prompt, 10)
    assert torch.equal(a, b)


def test_sampling_is_seed_deterministic_and_seeds_differ() -> None:
    model = fresh_model()
    torch.manual_seed(11)
    prompt = torch.randint(0, FIXTURE.vocab_size, (1, 6))
    a = generate_cached(model, prompt, 20, temperature=1.0, seed=1)
    b = generate_cached(model, prompt, 20, temperature=1.0, seed=1)
    c = generate_cached(model, prompt, 20, temperature=1.0, seed=2)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_cache_grows_by_one_token_per_step() -> None:
    model = fresh_model()
    prompt = torch.randint(0, FIXTURE.vocab_size, (1, 8))
    _, caches = model(prompt)
    assert cache_length(caches) == 8
    nxt = torch.tensor([[5]])
    _, caches = model(nxt, caches)
    assert cache_length(caches) == 9


def test_cached_forward_rejects_multi_token_step() -> None:
    model = fresh_model()
    _, caches = model(torch.randint(0, FIXTURE.vocab_size, (1, 4)))
    with pytest.raises(ValueError):
        model(torch.tensor([[1, 2]]), caches)
