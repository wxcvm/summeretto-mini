# Sprint 14 — incremental inference

Local PyTorch 2.10.0+cpu, two threads. Existing Sprint 12 aux=0.05 checkpoint, 189248 parameters, two layers, width 64, eight experts, top-2, one KV head. No optimizer steps. For the numerical probe only, the model context limit was raised from 48 to 1024, with identical weights. Random token IDs (seed 14), batch one.

- 1024-token full versus eight 128-token cached chunks: maximum absolute logit difference 1.0728836059570312e-6; assert_close atol=2e-5, rtol=2e-5 passed.
- FP32 KV cache payload at 1024 tokens: 262144 bytes.
- Fixed sequence of 128-token prefill plus 32 incremental tokens, median of three measured CPU trials after one warmup: full recomputation 129.63 ms; cached 37.45 ms (3.46x). Includes prefill, not sampling; not a general hardware benchmark.
- Local suite: 28/28 passed (eight new tests).
- Cache stores original KV heads, not repeated query heads. Current implementation concatenates cache and temporarily expands heads for attention. No paged or quantized cache, no sequence identity verification, no eviction, no semantic long-context benchmark. Caller must reuse cache only with the same unchanged model and sequence.
- 1024-token numerical equivalence is not evidence of useful long-context understanding. 3B/7B/10B remain untrained architecture targets, 256K remains unverified. No candidate promotion or v5.0 release.
