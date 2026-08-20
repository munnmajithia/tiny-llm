"""Byte-level tokenizer. Fixture-scale stand-in for the BPE that comes later."""


class ByteTokenizer:
    """Maps text to utf-8 bytes and back. Vocab is fixed at 256."""

    vocab_size: int = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(ids).decode("utf-8", errors="replace")
