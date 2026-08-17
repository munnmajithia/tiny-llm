import torch
from torch import Tensor, nn

from tiny_llm.data.corpus import sample_batch
from tiny_llm.model.gpt import GPT


@torch.no_grad()
def evaluate(
    model: GPT,
    tokens: Tensor,
    batch_size: int,
    seq_len: int,
    batches: int,
    seed: int,
) -> float:
    """Mean cross entropy over a fixed, seeded set of batches."""
    was_training = model.training
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    total = 0.0
    for _ in range(batches):
        x, y = sample_batch(tokens, batch_size, seq_len, generator)
        logits, _ = model(x)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
        )
        total += loss.item()
    if was_training:
        model.train()
    return total / batches


def perplexity(cross_entropy: float) -> float:
    return float(torch.exp(torch.tensor(cross_entropy)))
