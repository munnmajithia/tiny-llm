# tiny-llm

A small GPT trained from scratch, served from a from-scratch inference
engine — KV cache, batching, and a measured Triton kernel — with the
machinery under the model as the point.

> 🚧 Early development.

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

Every number in this README is regenerated from committed result files by
`make report`; nothing is hand-typed. Training/kernel numbers come only from
a designated GPU environment, recorded per run.

MIT.
