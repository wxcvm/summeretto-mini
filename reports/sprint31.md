# Sprint 31 — premature EOS diagnostics and matched loss ablation

Input: Sprint 30 expanded checkpoint SHA256 7b4e7a8e11b4b6c651df79967209b48536dbf9c51109838b784b8084aadbc99e. 10,287,168 parameters, context 48. Two matched arms (seed 3131, replay seed 3132), 24 AdamW updates each, lr .0005. Per arm 960 supervised and 3456 replay targets. Same numeric copying/comparison curriculum, old-task rehearsal and language replay; EOS target weight 1.0 versus .5, normalized by sum of active weights. All other answer tokens weighted 1. Batched greedy diagnostic generates the target length including EOS; exact matching requires all target tokens including EOS, early EOS counts as failure. The diagnostic continues after EOS solely for fixed-length measurement.

| Metric | Base | Weight 1 | Weight .5 |
|---|---:|---:|---:|
| Old exact /90 | 74 | 80 | 81 |
| Two-digit exact /128 | 0 | 0 | 0 |
| First token correct /128 | 45 | 48 | 46 |
| Premature EOS /128 | 121 | 124 | 114 |
| zh loss | .867799 | .829466 | .827068 |
| en loss | 1.843187 | 1.704452 | 1.694170 |
| code loss | .941273 | .895832 | .925118 |

Both candidates reload with matching outputs. 87/87 local tests passed including two new regression tests. Weight .5 reduces premature EOS on this reused development set, but neither arm fixes two-digit generation. No release promotion. Single seed, correlated queries from 16 unordered pairs, synthetic corpus, no fresh final holdout. No evidence of general math or language skill, no 3B or 256K capability. No weights published.

Reproduce:
python train31.py --checkpoint PATH_TO_SPRINT30_EXPANDED --out outputs/s31-weighted --steps 24 --eos-weight .5
python train31.py --checkpoint PATH_TO_SPRINT30_EXPANDED --out outputs/s31-control --steps 24 --eos-weight 1

Weighted SHA256 42a865ad53a11442f7f7983dabec808155eaf4ebd2b46e9845a6ee0b09b29fbb
Control SHA256 97adb8f4bd6ba4f8aff6d3dc41c313b2f87881253773e1d2ba76f776d92aea46
