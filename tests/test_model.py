import pytest
import torch

from tiny_llm.model.config import FIXTURE, ModelConfig
from tiny_llm.model.gpt import GPT


def test_forward_shape_and_dtype() -> None:
    torch.manual_seed(0)
    model = GPT(FIXTURE)
    tokens = torch.randint(0, FIXTURE.vocab_size, (2, 16))
    logits, caches = model(tokens)
    assert logits.shape == (2, 16, FIXTURE.vocab_size)
    assert logits.dtype == torch.float32
    assert len(caches) == FIXTURE.n_layers
    k, v = caches[0]
    assert k.shape == (2, FIXTURE.n_heads, 16, FIXTURE.head_dim)
    assert v.shape == k.shape


def test_config_param_count_matches_model() -> None:
    model = GPT(FIXTURE)
    assert model.n_params() == FIXTURE.n_params()


def test_embedding_is_tied_to_lm_head() -> None:
    model = GPT(FIXTURE)
    assert model.lm_head.weight is model.embed.weight


def test_config_rejects_odd_head_dim() -> None:
    with pytest.raises(ValueError):
        ModelConfig(d_model=10, n_heads=2)


def test_causality() -> None:
    # changing a future token must not change earlier logits
    torch.manual_seed(0)
    model = GPT(FIXTURE).eval()
    tokens = torch.randint(0, FIXTURE.vocab_size, (1, 12))
    with torch.no_grad():
        logits_a, _ = model(tokens)
        tokens_b = tokens.clone()
        tokens_b[0, -1] = (tokens_b[0, -1] + 1) % FIXTURE.vocab_size
        logits_b, _ = model(tokens_b)
    torch.testing.assert_close(logits_a[:, :-1], logits_b[:, :-1])


def test_fixture_overfits_tiny_batch() -> None:
    torch.manual_seed(0)
    model = GPT(FIXTURE)
    tokens = torch.randint(0, FIXTURE.vocab_size, (1, 32))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    loss = torch.tensor(0.0)
    for _ in range(120):
        logits, _ = model(tokens[:, :-1])
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, FIXTURE.vocab_size), tokens[:, 1:].reshape(-1)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2
