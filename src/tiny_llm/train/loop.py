"""Minimal seeded training loop for the fixture-scale config."""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

from tiny_llm.data.corpus import Split, sample_batch
from tiny_llm.model.config import ModelConfig
from tiny_llm.model.gpt import GPT

EVAL_SEED = 1234  # fixed so every eval sees the same val batches


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 300
    batch_size: int = 16
    seq_len: int = 128
    lr: float = 3e-3
    warmup_steps: int = 20
    weight_decay: float = 0.01
    seed: int = 0
    eval_every: int = 50
    eval_batches: int = 8


@dataclass
class TrainResult:
    baseline_val: float
    final_val: float
    history: list[dict[str, float]] = field(default_factory=list)


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def evaluate(model: GPT, stream: torch.Tensor, cfg: TrainConfig) -> float:
    g = torch.Generator().manual_seed(EVAL_SEED)
    model.eval()
    total = 0.0
    with torch.no_grad():
        for _ in range(cfg.eval_batches):
            x, y = sample_batch(stream, cfg.batch_size, min(cfg.seq_len, 64), g)
            logits = model.logits(x)
            total += F.cross_entropy(logits.flatten(0, 1), y.flatten()).item()
    model.train()
    return total / cfg.eval_batches


def train(
    model_cfg: ModelConfig, cfg: TrainConfig, split: Split, out_dir: Path | None = None
) -> TrainResult:
    torch.manual_seed(cfg.seed)
    model = GPT(model_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    g = torch.Generator().manual_seed(cfg.seed)

    result = TrainResult(baseline_val=evaluate(model, split.val, cfg), final_val=0.0)
    result.history.append({"step": 0, "val_loss": result.baseline_val})

    for step in range(cfg.steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, cfg)
        x, y = sample_batch(split.train, cfg.batch_size, cfg.seq_len, g)
        logits = model.logits(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
            val = evaluate(model, split.val, cfg)
            result.history.append({"step": step + 1, "train_loss": loss.item(), "val_loss": val})

    result.final_val = result.history[-1]["val_loss"]
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "metrics.jsonl").open("w") as f:
            for row in result.history:
                f.write(json.dumps(row) + "\n")
    return result
