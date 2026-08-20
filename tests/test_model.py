"""Model invariants: shapes, dtypes, param count, causality, determinism."""

import torch

from tiny_llm.model.config import FIXTURE, ModelConfig
from tiny_llm.model.gpt import GPT


def _unique_param_count(model: GPT) -> int:
    # tied weights count once, matching ModelConfig.num_params
    return sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())


def test_forward_shapes_and_dtype() -> None:
    torch.manual_seed(0)
    model = GPT(FIXTURE)
    idx = torch.randint(0, FIXTURE.vocab_size, (2, 16))
    logits, caches = model(idx)
    assert logits.shape == (2, 16, FIXTURE.vocab_size)
    assert logits.dtype == torch.float32
    assert len(caches) == FIXTURE.n_layers
    k, v = caches[0]
    assert k.shape == v.shape == (2, FIXTURE.n_heads, 16, FIXTURE.head_dim)


def test_param_count_matches_config() -> None:
    for cfg in (FIXTURE, ModelConfig(d_model=64, n_layers=2, n_heads=2, d_ff=128)):
        assert _unique_param_count(GPT(cfg)) == cfg.num_params()


def test_embeddings_are_tied() -> None:
    model = GPT(FIXTURE)
    assert model.lm_head.weight is model.tok_emb.weight


def test_causality() -> None:
    # changing a future token must not change logits at earlier positions
    torch.manual_seed(1)
    model = GPT(FIXTURE).eval()
    idx = torch.randint(0, FIXTURE.vocab_size, (1, 12))
    with torch.no_grad():
        base = model.logits(idx)
        mutated = idx.clone()
        mutated[0, -1] = (mutated[0, -1] + 1) % FIXTURE.vocab_size
        changed = model.logits(mutated)
    assert torch.allclose(base[0, :-1], changed[0, :-1], atol=1e-5)


def test_forward_is_deterministic() -> None:
    torch.manual_seed(2)
    model = GPT(FIXTURE).eval()
    idx = torch.randint(0, FIXTURE.vocab_size, (1, 8))
    with torch.no_grad():
        a = model.logits(idx)
        b = model.logits(idx)
    assert torch.equal(a, b)
