import hashlib

import torch

from tiny_llm.data.corpus import FIXTURE_CORPUS, load_tokens, sample_batch, split_tokens
from tiny_llm.data.tokenizer import ByteTokenizer


def token_digest(tokens: torch.Tensor) -> str:
    return hashlib.sha256(bytes(tokens.tolist())).hexdigest()


def test_round_trip() -> None:
    tok = ByteTokenizer()
    text = "Tom had a red ball.\n"
    assert tok.decode(tok.encode(text)) == text


def test_tokenization_is_deterministic() -> None:
    a = load_tokens(FIXTURE_CORPUS)
    b = load_tokens(FIXTURE_CORPUS)
    assert token_digest(a) == token_digest(b)
    assert a.dtype == torch.long
    assert int(a.max()) < ByteTokenizer.vocab_size


def test_fixture_corpus_digest_is_pinned() -> None:
    # freezes the committed corpus; update the digest when the corpus changes
    digest = token_digest(load_tokens(FIXTURE_CORPUS))
    assert digest == "8ad39cd19cdcfe7497d9a8f84bc91280f57874021b1e9fb764efa78ea7a2bf1a"


def test_split_is_contiguous_and_deterministic() -> None:
    tokens = load_tokens(FIXTURE_CORPUS)
    train, val = split_tokens(tokens, val_fraction=0.1)
    assert len(train) + len(val) == len(tokens)
    assert torch.equal(torch.cat((train, val)), tokens)
    assert len(val) == int(len(tokens) * 0.1)


def test_batches_are_seed_deterministic() -> None:
    tokens = load_tokens(FIXTURE_CORPUS)
    g1 = torch.Generator().manual_seed(3)
    g2 = torch.Generator().manual_seed(3)
    x1, y1 = sample_batch(tokens, 4, 32, g1)
    x2, y2 = sample_batch(tokens, 4, 32, g2)
    assert torch.equal(x1, x2)
    assert torch.equal(y1, y2)
    assert x1.shape == (4, 32)
    assert torch.equal(x1[:, 1:], y1[:, :-1])
