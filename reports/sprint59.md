# Sprint 59 — long-recall rehearsal ablation

Verified Sprint57 resume SHA256 a845fd366211985bcf3b6831ce7f927e472de4eef0b641f10b30a649815da0bf. 10791488 independent parameters, 8192 vocabulary, context field 32768, all1024 recent-dyadic architecture. Same starting weights and AdamW state, LR .000075, seed 5959, 20 updates per arm: 12 arithmetic, 4 source, 4 recall. Short control uses four 128-token replay batches; long arm uses 128/2048/128/2048. Same arithmetic/source batches and supervised target count, not matched sequence tokens or FLOPs. CPU two threads, deterministic algorithms, PyTorch 2.10.0+cpu. Short 7162 input positions and 1270 supervised targets, 3.613296 s training; long 45562 positions and 1270 targets, 15.025918 s. Aggregate 52724 positions including padding, 2540 targets. Reused Sprint58 evaluation.

| Metric | Base | Short replay | Long replay |
|---|---:|---:|---:|
| Source BPB | 4.14586095 | 3.87761578 | 3.87694045 |
| Standard one-digit addition /11 | 0 | 2 | 2 |
| Alternate one-digit addition /11 | 1 | 2 | 2 |
| Two-digit addition both templates /24 | 0 | 0 | 0 |
| Recall 128 /20 | 18 | 18 | 18 |
| Recall 512 /20 | 17 | 17 | 16 |
| Recall 2048 /20 | 11 | 6 | 8 |

Long replay partially mitigates 2048 regression vs short replay, but neither candidate matches original. Both improve source BPB and one-digit arithmetic, no two-digit gain. Retain Sprint57 baseline; no promotion. One seed, small repeatedly used dev set, no independent generalization or equal compute ablation. Same source license considerations as Sprint58. 50/50 local tests (Sprint43–59 subset), not full historical suite. Full/weights-only tensors match, attention metadata matches, tied embedding, 126 optimizer slots and finite reloaded logits in both arms. Weights not committed. No vocabulary growth, 102M recovery, 128K update, or effective 256K memory.

Short resume SHA256 598183b019fe7e714bbad75bb5b9e8047117d06dde3549a6be61c937f02361ac; weights 56eb15ba6473eb00dac781a598ad2d4d8603a179fbc0c756329f0650156348d8.
Long resume SHA256 7363d0809bba09975c75b65b2acb6c1144f88156c67c646e672feef03d6288d0; weights 7d6b9f71ce949dbc9c9ca994f90bbde0b1fa55fabc27a0c438a9589b5114937c.

Reproduce: python train59.py --checkpoint PATH_TO_SPRINT57 --expected-sha a845fd366211985bcf3b6831ce7f927e472de4eef0b641f10b30a649815da0bf --out outputs/s59-long --steps 20 --long-replay
Omit --long-replay and choose a separate output directory for control.
