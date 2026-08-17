import time

import torch

from tiny_llm.data.corpus import FIXTURE_CORPUS, load_tokens, split_tokens
from tiny_llm.model.config import FIXTURE
from tiny_llm.model.gpt import GPT
from tiny_llm.train.loop import FIXTURE_TRAIN, baseline_val_loss, lr_at, train

TRAIN_BUDGET_SECONDS = 60.0


def test_lr_schedule_warms_up_then_decays() -> None:
    cfg = FIXTURE_TRAIN
    assert lr_at(0, cfg) < cfg.lr
    assert lr_at(cfg.warmup_steps - 1, cfg) == cfg.lr
    assert lr_at(cfg.steps - 1, cfg) < cfg.lr
    assert lr_at(cfg.steps - 1, cfg) >= cfg.min_lr


def test_untrained_baseline_is_near_uniform() -> None:
    torch.manual_seed(0)
    model = GPT(FIXTURE)
    _, val = split_tokens(load_tokens(FIXTURE_CORPUS))
    baseline = baseline_val_loss(model, val, FIXTURE_TRAIN)
    uniform = torch.log(torch.tensor(float(FIXTURE.vocab_size))).item()
    assert abs(baseline - uniform) < 0.5


def test_fixture_training_learns_within_budget() -> None:
    torch.manual_seed(0)
    model = GPT(FIXTURE)
    train_tokens, val_tokens = split_tokens(load_tokens(FIXTURE_CORPUS))
    baseline = baseline_val_loss(model, val_tokens, FIXTURE_TRAIN)

    start = time.monotonic()
    curve = train(model, train_tokens, val_tokens, FIXTURE_TRAIN)
    elapsed = time.monotonic() - start

    final = curve[-1]["val_loss"]
    assert final < baseline / 2, f"val loss {final} did not fall below {baseline}"
    assert curve[-1]["val_loss"] < curve[0]["val_loss"]
    # CI budget guard, not a published measurement
    assert elapsed < TRAIN_BUDGET_SECONDS


def test_training_is_seed_deterministic() -> None:
    train_tokens, val_tokens = split_tokens(load_tokens(FIXTURE_CORPUS))
    short = type(FIXTURE_TRAIN)(steps=20, eval_every=10, eval_batches=2)

    torch.manual_seed(0)
    curve_a = train(GPT(FIXTURE), train_tokens, val_tokens, short)
    torch.manual_seed(0)
    curve_b = train(GPT(FIXTURE), train_tokens, val_tokens, short)
    assert curve_a == curve_b
