# Sprint 15 — experimental INT8 KV storage

Local PyTorch 2.10.0+cpu, 2 threads. Sprint 12 aux=0.05 checkpoint, 189248 parameters, same weights, context limit 1024 for numerical probe. Random IDs seed 1515, batch 1, eight 128-token chunks. Compare FP32 append cache to per-vector symmetric INT8 with FP32 scale. Local tests 31/31.

| Metric | Value |
|---|---:|
| FP32 cache payload | 262144 bytes |
| INT8 cache payload including scales | 81920 bytes |
| Stored payload reduction | 68.75% |
| Maximum absolute logit difference | 0.33571624755859375 |
| Top-1 logit agreement | 1024/1024 |

Not accepted as default: the maximum logit error is substantial. Top-1 agreement on random IDs does not establish semantic quality. No optimization steps or new trained weights. Full history is dequantized for attention and concatenated, so storage reduction is not peak RAM or latency reduction. The old quantized values are not requantized on append. No 256K capability demonstrated. Retain FP32 reference path.

For head dimension 128, FP32 scale overhead per vector is 4 bytes, so hypothetical INT8 payload is 132/256 = 51.5625% of BF16 payload; no runtime benchmark at that scale.
