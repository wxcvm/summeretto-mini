# Sprints 24–25 — synthetic comparison training

Sprint 24: 189248-parameter MoE; 100 steps per arm; answer-only 79/90 and replay 55/90 exact, original 0/90. Replay is an experimental candidate, not a released main checkpoint.

Sprint 25 starts from Sprint 24 replay checkpoint SHA256 645e64d304c099e6c5734f6aeafd9b7c9f0afd5d7b9895113c83b3df0ba85323. Four arms, 100 steps each, AdamW 0.0007, seeds 2501 and 2502, replay loss coefficients 0.15 and 0.50. Total 8000 supervised answer tokens and 57600 replay target tokens. 392 generated training examples and 82 held-out queries; unordered numeric pairs disjoint within this sprint, but previous training may include the single-digit pairs. Same 82 test questions reused across all arms. Full autoregressive token sequence including EOS must match.

| Seed | Replay coefficient | New exact /82 | Prior exact /90 | zh / en / code retention loss |
|---|---:|---:|---:|---|
| Base | — | 8 | 55 | 1.5517 / 2.5548 / 1.7752 |
| 2501 | .15 | 6 | 33 | 1.1473 / 2.2247 / 1.3586 |
| 2501 | .50 | 9 | 40 | 1.0018 / 2.1512 / 1.2413 |
| 2502 | .15 | 6 | 39 | 1.0937 / 2.2985 / 1.3888 |
| 2502 | .50 | 8 | 44 | .9749 / 2.1663 / 1.2677 |

All four checkpoints reloaded and output equivalence verified. 71/71 local tests passed. Reject all new checkpoints for promotion: previous task performance declines, new task results remain weak. Repeated synthetic-template retention loss is not general language competence. Prior benchmark has been reused, not a fresh final release holdout. No large-model or long-context milestone demonstrated. No model-generated teacher labels, no weights published. Replay coefficient is a loss multiplier, not sample proportion.

Reproduce with trusted local checkpoints:
python train24.py --checkpoint PATH_TO_SPRINT12 --out outputs/sprint24
python train25.py --checkpoint outputs/sprint24/replay.pt --out outputs/sprint25 --steps 100
python -m unittest discover -s tests
