# Sprint 18 — synthetic associative recall

CPU, two threads. Existing Sprint 12 aux=0.05 checkpoint, 189248 independent parameters. Train on programmatically sampled key/value pairs (4,8,16), 80 AdamW steps at lr=0.001, 16 examples per step, 1280 supervised answer targets. Separate random seeds (1818 training, 1819 plus pair count testing). New test: 64 examples per length. Targets computed directly by lookup, not teacher model output.

| Pairs | Input tokens | Unrestricted exact before/after | Restricted choice before/after | Loss before/after |
|---|---:|---:|---:|---:|
| 4 | 10 | 0/64 -> 0/64 | 14 -> 22 | 5.6703 -> 4.9468 |
| 8 | 18 | 1/64 -> 0/64 | 13 -> 9 | 5.5241 -> 4.9894 |
| 16 | 34 | 1/64 -> 0/64 | 5 -> 4 | 5.6116 -> 4.8977 |
| 32 | 66 | 0/64 -> 1/64 | 1 -> 3 | 5.5609 -> 4.9886 |
| 64 | 130 | 0/64 -> 0/64 | 0 -> 0 | 5.5139 -> 5.0103 |
| 128 | 258 | 0/64 -> 0/64 | 1 -> 0 | 5.5416 -> 4.9778 |

Unrestricted 2/384 -> 1/384; restricted 34/384 -> 38/384. Restricted-choice random baseline varies by pair count (1/n). No robust recall improvement. Checkpoint reloaded successfully. Local tests 40/40 passed. **Reject candidate promotion.** No language retention test, one training seed, small synthetic task. This does not establish natural-language retrieval or long-context understanding. Sprint 17's 4096-token numerical cache check remains a separate result. No full-size 3B training.

Reproduce: python retrieval18.py --checkpoint PATH --out outputs/sprint18 --steps 80

Base SHA256: 686d86c003a54a46bf3a386b601d08e31d57e2a72352b75954a9bc48bba3ae4d
Candidate SHA256: c3da0eb1255e318c2d299aa856b2645944c36dcbba7cdc26ce7ee632f726c373

Weights not published to repository. Next: improve associative mechanism with controlled ablations and multi-seed validation before scaling sequence length.
