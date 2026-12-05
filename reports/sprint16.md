# Sprint 16 — asymmetric KV storage

CPU, PyTorch 2.10.0+cpu, Sprint 12 aux=0.05 checkpoint SHA256 686d86c003a54a46bf3a386b601d08e31d57e2a72352b75954a9bc48bba3ae4d. 189248 parameters. Three seeds 1515, 1616, 1717, each 1024 random IDs, 128-token chunks. Reference: FP32 cached inference, context limit raised for numerical test. No new training.

| K / V | Storage bytes | Worst absolute logit error | Top1 agreement |
|---|---:|---:|---:|
| INT8 / INT8 | 81920 | 0.49920398 | 3069/3072 |
| FP16 / INT8 | 106496 | 0.49920893 | 3069/3072 |
| INT8 / FP16 | 106496 | 0.000119701 | 3072/3072 |
| FP16 / FP16 | 131072 | 0.000104785 | 3072/3072 |

Asymmetric INT8 K and FP16 V is the preferred experimental option, reducing stored payload by 59.375% against FP32, with low errors in this probe. Original reference unchanged. Local tests 34/34. Reproduce with python probe16.py --checkpoint PATH --out outputs/sprint16.json (trusted Sprint 12 checkpoint required, not published). Three random sequences from one small model cannot establish semantic quality or generalize to other checkpoints. Full cache materialization and concatenation remain; no peak memory or speed claim. No 3B or 256K capability established.