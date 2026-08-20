"""Fixture corpus loading and the deterministic train/val split."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch

from tiny_llm.data.tokenizer import ByteTokenizer

FIXTURE_CORPUS = Path(__file__).resolve().parents[3] / "fixtures" / "corpus.txt"

# a doc lands in val when its content hash mod VAL_MOD hits 0, so the split
# is a property of the text itself, not of load order or a shuffle seed
VAL_MOD = 8


def _is_val(doc: str) -> bool:
    digest = hashlib.sha256(doc.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % VAL_MOD == 0


@dataclass
class Split:
    train: torch.Tensor  # 1-d int64 token stream
    val: torch.Tensor


def load_documents(path: Path = FIXTURE_CORPUS) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return [doc.strip() for doc in text.split("\n\n") if doc.strip()]


def load_split(path: Path = FIXTURE_CORPUS) -> Split:
    tok = ByteTokenizer()
    train_ids: list[int] = []
    val_ids: list[int] = []
    for doc in load_documents(path):
        ids = tok.encode(doc + "\n\n")
        (val_ids if _is_val(doc) else train_ids).extend(ids)
    return Split(
        train=torch.tensor(train_ids, dtype=torch.int64),
        val=torch.tensor(val_ids, dtype=torch.int64),
    )


def sample_batch(
    stream: torch.Tensor, batch_size: int, seq_len: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random contiguous windows: inputs and next-token targets."""
    starts = torch.randint(0, len(stream) - seq_len - 1, (batch_size,), generator=generator)
    x = torch.stack([stream[s : s + seq_len] for s in starts])
    y = torch.stack([stream[s + 1 : s + seq_len + 1] for s in starts])
    return x, y
