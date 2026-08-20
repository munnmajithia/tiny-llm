"""Tokenizer and split determinism: same corpus in, same tokens out, always."""

import hashlib

import torch

from tiny_llm.data.corpus import load_documents, load_split, sample_batch
from tiny_llm.data.tokenizer import ByteTokenizer


def _sha(t: torch.Tensor) -> str:
    return hashlib.sha256(bytes(t.to(torch.uint8).tolist())).hexdigest()


def test_roundtrip() -> None:
    tok = ByteTokenizer()
    text = "The dog ran after the ball.\n"
    assert tok.decode(tok.encode(text)) == text
    assert all(0 <= i < tok.vocab_size for i in tok.encode(text))


def test_split_is_deterministic() -> None:
    a, b = load_split(), load_split()
    assert torch.equal(a.train, b.train)
    assert torch.equal(a.val, b.val)


def test_split_hashes_pinned() -> None:
    # pinned hashes: any change to the committed corpus or the split rule
    # must show up here as an explicit test update
    s = load_split()
    assert _sha(s.train) == "122e400679cec037cb73afe956d16de8df070c4b72f6d57b05e3ad1a945aaa45"
    assert _sha(s.val) == "740d5d7fb23478f4b2845ed4a1fdfdf18fbe9a878f356880c40100224defe101"


def test_split_covers_corpus_disjointly() -> None:
    docs = load_documents()
    s = load_split()
    total = sum(len((d + "\n\n").encode("utf-8")) for d in docs)
    assert len(s.train) + len(s.val) == total
    assert len(s.val) > 0
    assert len(s.train) > 4 * len(s.val)


def test_sample_batch_shapes_and_determinism() -> None:
    s = load_split()
    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    x1, y1 = sample_batch(s.train, batch_size=4, seq_len=32, generator=g1)
    x2, y2 = sample_batch(s.train, batch_size=4, seq_len=32, generator=g2)
    assert x1.shape == y1.shape == (4, 32)
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert torch.equal(x1[:, 1:], y1[:, :-1])
