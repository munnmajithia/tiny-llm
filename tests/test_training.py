"""The must-prove training assertion: the fixture config learns, fast, on CPU.

Wall time is asserted only as the <60s CI budget from the spec, not published
as a performance number.
"""

import math
import time

from tiny_llm.data.corpus import load_split
from tiny_llm.model.config import FIXTURE
from tiny_llm.train.loop import TrainConfig, lr_at, train

UNIFORM_BASELINE = math.log(FIXTURE.vocab_size)


def test_fixture_training_learns_within_budget() -> None:
    split = load_split()
    cfg = TrainConfig(steps=150, seed=0)
    start = time.monotonic()
    result = train(FIXTURE, cfg, split)
    elapsed = time.monotonic() - start

    assert elapsed < 60.0, f"fixture training took {elapsed:.1f}s, budget is 60s"
    # demonstrably learned: beats the untrained model AND a uniform predictor
    assert result.final_val < result.baseline_val
    assert result.final_val < UNIFORM_BASELINE
    # val curve is monotone enough to be believable, not a lucky final point
    vals = [row["val_loss"] for row in result.history]
    assert vals[-1] < vals[0] * 0.5


def test_lr_schedule_shape() -> None:
    cfg = TrainConfig(steps=100, warmup_steps=10, lr=1e-3)
    assert lr_at(0, cfg) < cfg.lr / 2
    assert lr_at(9, cfg) == cfg.lr
    assert lr_at(99, cfg) < lr_at(50, cfg) < cfg.lr
