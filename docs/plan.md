# POC plan — CPU model-and-serving spine

Scope for the proof of concept: the full spine of the project at fixture
scale, entirely on CPU. Everything here runs in CI; nothing needs a GPU or
a dollar.

## What the POC delivers

1. **Model** — decoder-only transformer (RMSNorm, RoPE, SwiGLU, tied
   embeddings), config-driven, with the parameter count reported by the
   config and verified against the instantiated model.
2. **Tokenizer + data path** — from-scratch byte-level tokenizer (vocab 256)
   over a tiny committed fixture corpus, deterministic end to end, with a
   contiguous train/val split. A trained BPE with a real corpus census
   arrives with C0.3 at full scope; byte-level is the fixture-scale call.
3. **Training loop** — AdamW, warmup + cosine schedule, gradient clipping,
   seeded; local JSONL metrics; result files record git SHA, environment,
   dtype and seed. The fixture config trains on CPU in under 60 seconds and
   CI asserts the val loss lands demonstrably below the untrained baseline.
   The loss curve is committed as a result artifact (dev-only, fixture
   scale — not a published number).
4. **KV-cache decode + sampling** — incremental decode with a per-layer KV
   cache, proven token-for-token identical to full-recompute decode across
   seeds and prompt lengths; greedy and temperature sampling, both
   seed-deterministic under test.
5. **Reporting** — `make report` regenerates the README's results section
   from committed result JSON; nothing hand-typed.

## Deliberately out of scope (stay chunked)

- GPU training runs and persona adapters (C1.3/C1.4 — $ gated).
- Batching server, persona routing, Triton kernels (C2.2/C2.3).
- Demo and polish (C3.x).
- Performance numbers of any kind. Parity comes before speed, and speed
  is not measured here.

## Commit sequence

Roughly: plan → scaffold (uv, ruff, mypy, pytest, Makefile) → CI → model
config → norm/rope/swiglu modules → transformer forward → model tests →
tokenizer + data path → data tests → training loop → eval + result writer →
training-learns test → KV-cache decode + sampling → parity tests → committed
fixture curve + report wiring → README.

Each commit is one logical change and CI is green at every step.
