"""CLI entry: train the fixture config on the committed corpus.

Writes metrics.jsonl and result.json to --out. Losses only, no timings:
this machine's numbers are dev-only per the bench methodology.
"""

import argparse
import json
from pathlib import Path

from tiny_llm.data.corpus import load_split
from tiny_llm.model.config import FIXTURE
from tiny_llm.train.loop import TrainConfig, train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=["fixture"], default="fixture")
    parser.add_argument("--out", type=Path, default=Path("runs/fixture-cpu"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = TrainConfig(seed=args.seed)
    result = train(FIXTURE, cfg, load_split(), out_dir=args.out)

    summary = {
        "config": "fixture",
        "params": FIXTURE.num_params(),
        "seed": cfg.seed,
        "steps": cfg.steps,
        "dtype": "float32",
        "device": "cpu",
        "baseline_val_loss": round(result.baseline_val, 4),
        "final_val_loss": round(result.final_val, 4),
    }
    (args.out / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
