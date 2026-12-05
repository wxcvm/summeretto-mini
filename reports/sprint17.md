# Sprint 17 — paged FP32 reference cache

Local PyTorch 2.10.0+cpu, two threads, trained Sprint 12 aux=0.05 checkpoint (189248 parameters), no new training. Context limit temporarily raised to 4096 for random-token numerical tests (seed 1717), batch one, chunks of 128.

- All 38 local tests passed, including four new tests.
- 4096/4096 argmax agreement; max logit error 1.430511474609375e-6.
- Both cache payloads 1048576 bytes at exact page boundary. Partial pages incur allocation padding.
- 4096-token single timing: append 257.57 ms; paged 335.95 ms.
- 512-token prefix followed by 32 single-token appends, median of three runs after one warmup, excluding prefill: append 32.09 ms; paged 50.19 ms.
- Existing cache page addresses and contents preserved during append. Blockwise online softmax avoids whole-history concatenation and explicit repeated KV heads.

Numerically valid but slower in this CPU probe; keep optional, not default. Not a fused kernel or a production serving engine; mutable single-sequence cache, caller must not modify model or reuse for other histories. No measured peak-RAM improvement, no semantic long-context test, no evidence of 256K capability. The timing comparison does not establish performance on other hardware or model sizes. No 3B weights trained.

Reproduce: python probe17.py --checkpoint PATH --out outputs/sprint17.json (trusted Sprint 12 checkpoint, not published).
