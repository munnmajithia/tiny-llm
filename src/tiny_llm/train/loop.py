import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from tiny_llm.data.corpus import sample_batch
from tiny_llm.eval.loss import evaluate
from tiny_llm.model.gpt import GPT


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 300
    batch_size: int = 16
    seq_len: int = 64
    lr: float = 3e-3
    min_lr: float = 3e-4
    warmup_steps: int = 30
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_every: int = 50
    eval_batches: int = 8
    seed: int = 0


FIXTURE_TRAIN = TrainConfig()


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return cfg.min_lr + (cfg.lr - cfg.min_lr) * cosine


def train(
    model: GPT,
    train_tokens: Tensor,
    val_tokens: Tensor,
    cfg: TrainConfig,
    metrics_path: Path | None = None,
) -> list[dict[str, float]]:
    torch.manual_seed(cfg.seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    curve: list[dict[str, float]] = []
    lines: list[str] = []

    model.train()
    for step in range(cfg.steps):
        lr = lr_at(step, cfg)
        for group in opt.param_groups:
            group["lr"] = lr

        x, y = sample_batch(train_tokens, cfg.batch_size, cfg.seq_len, generator)
        logits, _ = model(x)
        loss = nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

        last = step == cfg.steps - 1
        if (step + 1) % cfg.eval_every == 0 or last:
            val = evaluate(
                model,
                val_tokens,
                cfg.batch_size,
                cfg.seq_len,
                cfg.eval_batches,
                seed=cfg.seed + 1,
            )
            point = {
                "step": float(step + 1),
                "lr": lr,
                "train_loss": loss.item(),
                "val_loss": val,
            }
            curve.append(point)
            lines.append(json.dumps(point))

    if metrics_path is not None:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text("\n".join(lines) + "\n")
    return curve


def baseline_val_loss(model: GPT, val_tokens: Tensor, cfg: TrainConfig) -> float:
    return evaluate(
        model,
        val_tokens,
        cfg.batch_size,
        cfg.seq_len,
        cfg.eval_batches,
        seed=cfg.seed + 1,
    )


def train_config_dict(cfg: TrainConfig) -> dict[str, float]:
    return {k: float(v) for k, v in asdict(cfg).items()}
