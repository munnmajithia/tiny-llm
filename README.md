# tiny-llm

A small GPT trained from scratch, served from a from-scratch inference
engine — KV cache, batching, and a measured Triton kernel — with the
machinery under the model as the point.

Three artifacts, one story — the modern pipeline in miniature:

1. **The model** — a 10–50M-parameter decoder-only transformer (RMSNorm,
   RoPE, SwiGLU) trained from scratch with committed loss curves and
   same-token-budget ablations, then post-trained into **a growing cast of
   public-domain literary characters** via from-scratch LoRA adapters — one
   tiny adapter per character, base weights frozen, every persona scored by a
   committed eval including a cross-character confusion matrix. Fluent form,
   toddler content — and it owns that.
2. **The engine** — a from-scratch decode path (KV cache, sampling, static
   batching, **per-request persona routing**: pick base or any character,
   switch without a restart) proven **token-for-token identical** to a
   reference implementation before any speed claim, plus one fused Triton
   kernel benchmarked honestly against its eager baseline — null results
   published.

## What works today (CPU-only proof of concept)

The model-and-serving spine, proven at fixture scale without a GPU:

- **Model**: config-driven decoder-only transformer — RMSNorm, RoPE, SwiGLU,
  tied embeddings. Parameter count is computed from the config and asserted
  against the built model. Shape, dtype, causality, and determinism are
  tested.
- **Data**: a committed fixture corpus with a from-scratch byte-level
  tokenizer and a content-hash train/val split — tokenization is
  deterministic, and the split hashes are pinned in tests.
- **Training**: a seeded AdamW loop (warmup + cosine) trains the ~0.7M-param
  fixture config on CPU in under a minute. CI asserts val loss falls well
  below the untrained baseline; the loss curve is committed at
  [`runs/fixture-cpu/`](runs/fixture-cpu/).
- **Decode**: incremental KV-cache decode is **token-for-token identical** to
  naive full-recompute decode, tested across seeds and prompt lengths, for
  greedy and temperature sampling; sampling is seed-deterministic.

What the POC deliberately does **not** do: no GPU training runs, no LoRA or
personas, no server, no Triton kernel, no demo — and **no performance
numbers of any kind**. Parity comes before speed claims; those stay gated
behind later chunks per `docs/plan.md`.

Expectation, stated honestly: at this scale the model learns fluent *form*,
not knowledge. The fixture model is a correctness harness, not a chatbot —
and the eventual 10–50M model will still be fluent-not-knowledgeable; the
persona work later shapes its voice, not its brain.

## Run it

```sh
uv sync            # CPU-only torch
make test          # full suite, includes the <60s fixture training
make lint          # ruff + mypy
make train-fixture # regenerate runs/fixture-cpu from the committed corpus
```

Every number in this README is regenerated from committed result files;
nothing is hand-typed. Training/kernel numbers come only from a designated
GPU environment, recorded per run.

MIT.
