"""Fixture-scale training run. Writes the committed result artifact.

Dev-only by bench-methodology.md: fixture runs record quality (loss curve),
never timing, and are never published as performance numbers.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from tiny_llm.data.corpus import FIXTURE_CORPUS, load_tokens, split_tokens
from tiny_llm.eval.results import RunResult
from tiny_llm.model.config import FIXTURE
from tiny_llm.model.gpt import GPT
from tiny_llm.train.loop import FIXTURE_TRAIN, baseline_val_loss, train

RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"
METRICS_DIR = Path(__file__).resolve().parents[3] / "runs"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="fixture")
    parser.add_argument("--seed", type=int, default=FIXTURE_TRAIN.seed)
    args = parser.parse_args()

    cfg = FIXTURE
    train_cfg = type(FIXTURE_TRAIN)(**{**asdict(FIXTURE_TRAIN), "seed": args.seed})

    torch.manual_seed(train_cfg.seed)
    model = GPT(cfg)
    train_tokens, val_tokens = split_tokens(load_tokens(FIXTURE_CORPUS))

    baseline = baseline_val_loss(model, val_tokens, train_cfg)
    curve = train(
        model,
        train_tokens,
        val_tokens,
        train_cfg,
        metrics_path=METRICS_DIR / f"{args.name}.jsonl",
    )

    result = RunResult(
        name=args.name,
        seed=train_cfg.seed,
        dtype=str(next(model.parameters()).dtype).removeprefix("torch."),
        config={**asdict(cfg), "n_params": cfg.n_params()},
        train_config=asdict(train_cfg),
        baseline_val_loss=round(baseline, 6),
        final_val_loss=round(curve[-1]["val_loss"], 6),
        curve=[{k: round(v, 6) for k, v in point.items()} for point in curve],
    )
    result.write(RESULTS_DIR / f"{args.name}.json")
    print(f"wrote {RESULTS_DIR / f'{args.name}.json'}")


if __name__ == "__main__":
    main()
