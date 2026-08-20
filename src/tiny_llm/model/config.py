"""Model config. The fixture config is the one CI trains."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 256
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 256  # swiglu hidden width
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    def num_params(self) -> int:
        # embedding is tied to the output head so it counts once
        embed = self.vocab_size * self.d_model
        attn = 4 * self.d_model * self.d_model
        mlp = 3 * self.d_model * self.d_ff
        norms = 2 * self.d_model
        return embed + self.n_layers * (attn + mlp + norms) + self.d_model


# trains on CPU in well under a minute
FIXTURE = ModelConfig()
