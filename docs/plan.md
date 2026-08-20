# POC plan

Goal: prove the model-and-serving spine entirely on CPU. A from-scratch
decoder-only GPT (RMSNorm, RoPE, SwiGLU) that demonstrably learns on a tiny
committed fixture corpus, plus a KV-cache decode path with token-for-token
parity against naive full-recompute decode. No GPU, no dollars, no speed
numbers.

## Scope

- **Tokenizer + data**: from-scratch byte-level tokenizer (vocab 256),
  deterministic tokenization of a committed fixture corpus, deterministic
  train/val split. BPE at real scale is a later chunk; byte-level is the
  fixture-scale call.
- **Model**: config-driven decoder-only transformer — RMSNorm, RoPE, SwiGLU,
  weight tying. Parameter count computed from config. Fixture config well
  under 1M params.
- **Training**: minimal AdamW loop with warmup + cosine schedule, seeded,
  val-loss eval on the held-out split, JSONL metrics. Fixture run trains on
  CPU in under 60 seconds; CI asserts val loss falls below the untrained
  baseline. The fixture curve is committed as an artifact.
- **Decode**: KV-cache incremental decode plus greedy and temperature
  sampling. Parity test: incremental decode matches full-recompute decode
  token-for-token across seeds and prompt lengths. Sampling is
  seed-deterministic.

## Non-goals (deliberate)

GPU training runs, LoRA/persona adapters, batching server, persona routing,
Triton kernels, demo, and any performance number whatsoever. Those stay
chunked behind their gates.

## Commit plan

1. docs: this plan
2. chore: package scaffold (uv, ruff, mypy, pytest, Makefile)
3. ci: lint + test workflow
4. feat: byte tokenizer + fixture corpus + split
5. test: tokenizer determinism + split
6. feat: model config + param counting
7. feat: decoder-only transformer blocks
8. test: forward shape/dtype + param count
9. feat: training loop + val eval + metrics
10. test: fixture training beats untrained baseline (<60s CPU)
11. chore: committed fixture curve artifact
12. feat: KV-cache decode + greedy/temperature sampling
13. test: KV parity across seeds/prompt lengths + sampling determinism
14. docs: README — what this proves, what it does not

## Acceptance

Every must-prove item in the spec maps to a test or committed artifact:
shape/dtype + param count tests (model), determinism tests (tokenizer/split),
CI-asserted learning + committed curve (training), parity tests (KV decode),
seeded sampling tests (sampling). CI green on every commit.
