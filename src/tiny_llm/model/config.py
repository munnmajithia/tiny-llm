from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 256
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 256
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must divide evenly into n_heads")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("head dim must be even for rope")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def n_params(self) -> int:
        # embedding is tied with the lm head so it counts once
        embed = self.vocab_size * self.d_model
        attn = 4 * self.d_model * self.d_model
        mlp = 3 * self.d_model * self.d_ff
        norms = 2 * self.d_model * self.n_layers + self.d_model
        return embed + self.n_layers * (attn + mlp) + norms


FIXTURE = ModelConfig()
