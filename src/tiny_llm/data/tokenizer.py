import torch
from torch import Tensor


class ByteTokenizer:
    """Byte level tokenizer, vocab is exactly the 256 byte values.

    Fixture scale stand-in. Full scope (C0.3) trains a BPE with a real
    vocab decided from corpus stats.
    """

    vocab_size = 256

    def encode(self, text: str) -> Tensor:
        return torch.tensor(list(text.encode("utf-8")), dtype=torch.long)

    def decode(self, tokens: Tensor) -> str:
        return bytes(tokens.tolist()).decode("utf-8", errors="replace")
