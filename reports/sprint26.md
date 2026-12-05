# Sprint 26 — depth growth and arithmetic rehearsal

From the Sprint 24 replay candidate, add two identity-initialized residual blocks (zero attention output and expert down projections). Compare 2-layer 189248-param and 4-layer 358464-param models with the same curriculum and sampling seeds. 80 updates per arm, 1388 supervised answer tokens and 11520 language replay tokens per arm. Seed 2626, AdamW lr .0007. Original answer-task rehearsal included in half of each arithmetic batch. Both checkpoints reload successfully. Initial maximum absolute logit difference 0 on the fixed random probe. All 74 local unit tests passed.

| Arm | Previous exact /90 | New exact /82 | zh/en/code loss |
|---|---:|---:|---|
| Base | 55 | 8 | 1.5517/2.5548/1.7752 |
| 2 layers | 57 | 9 | 1.0390/2.2539/1.3374 |
| 4 layers | 69 | 8 | 1.0668/2.2519/1.3269 |

Two-digit exact: 0/64 in both arms. Keep expanded checkpoint as research candidate only; no release promotion. Single seed, reused development tests, overlapping prior single-digit tasks, synthetic labels and same-template language retention. Depth and parameter count confounded; this is not a compute-matched comparison. Context remains 48. No 3B or 256K capability. Checkpoints not committed.

Reproduce: python train26.py --checkpoint PATH_TO_SPRINT24_REPLAY --out outputs/sprint26 --steps 80

Expanded checkpoint SHA256: 69cfd186226a8675105063695f94aaecf760833650fc47457bb4138417be8f5f
Control SHA256: 0d858e409ddfc686a84048d2d5d78aadfaf306e161ecb9dc3872c996d59ea015
