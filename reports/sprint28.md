# Sprint 28 — candidate ranking ablation

From Sprint 27 widened checkpoint SHA256 201d9b892f20e5a3b0ccd52f0cff017baf7baa4c2ac91a5beace1fd7cd982b41. Actual parameters 1,046,592. Two arms with 24 AdamW steps each, same seed 2828, lr .0007, candidate sequence likelihood with EOS, positive CE plus optional softplus negative-positive margin penalty, coefficient 0 or 1. Prior arithmetic rehearsal and language replay each coefficient .5. Holdout 32 unordered pairs excluded from earlier Sprint25 and Sprint27 holdouts, both input orders and min/max yield 128 queries. The queries are correlated, not 128 independent pairs.

| Metric | Base | CE | CE + ranking |
|---|---:|---:|---:|
| max restricted /64 | 60 | 55 | 54 |
| min restricted /64 | 14 | 18 | 25 |
| free generation /128 | 0 | 0 | 0 |
| previous exact /90 | 78 | 79 | 73 |
| zh loss | .900573 | .898941 | 1.021275 |
| en loss | 1.907645 | 1.783152 | 1.817556 |
| code loss | 1.050210 | .962767 | .941457 |

80/80 local unittest passed (3 new). No candidate promoted. Restricted choice is not unrestricted generation; max/min imbalance may indicate preference for higher numbers, not operation understanding. One seed, small development test, no general reasoning claim. No checkpoint release, no 3B or 256K validation.

Reproduce: python train28.py --checkpoint PATH_TO_SPRINT27_WIDENED --out outputs/sprint28 --steps 24

Candidate SHA256 CE: 50ffc2d9f06b02bd65f67e1f17ef68b02c4a25c447efa2ff5b4b02a3d4cd7142
Candidate SHA256 CE+ranking: 0edcb442e3fae7ff74e3c0475e2522cabf347f4bf9461e6ccda343e88e68d2ed
