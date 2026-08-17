from pathlib import Path

import torch
from torch import Tensor

from tiny_llm.data.tokenizer import ByteTokenizer

FIXTURE_CORPUS = Path(__file__).resolve().parents[3] / "fixtures" / "corpus.txt"


def load_tokens(path: Path) -> Tensor:
    return ByteTokenizer().encode(path.read_text(encoding="utf-8"))


def split_tokens(tokens: Tensor, val_fraction: float = 0.1) -> tuple[Tensor, Tensor]:
    # contiguous split keeps it deterministic for a given corpus
    n_val = int(len(tokens) * val_fraction)
    return tokens[:-n_val], tokens[-n_val:]


def sample_batch(
    tokens: Tensor, batch_size: int, seq_len: int, generator: torch.Generator
) -> tuple[Tensor, Tensor]:
    starts = torch.randint(
        0, len(tokens) - seq_len - 1, (batch_size,), generator=generator
    )
    x = torch.stack([tokens[s : s + seq_len] for s in starts])
    y = torch.stack([tokens[s + 1 : s + seq_len + 1] for s in starts])
    return x, y
