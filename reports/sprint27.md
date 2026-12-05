# Sprint 27 — expert FFN widening

Widen each expert from FFN 48 to 160, retain existing gate/up rows and down columns, zero new down columns. Four layers, eight experts top-2, width 64, context 48. Independent parameters 358464 -> 1046592. Fixed FP32 random probe maximum initial logit error 1.430511474609375e-6. CPU PyTorch 2.10.0+cpu; seed 2727; 80 AdamW steps at lr .0007; 2560 supervised and 11520 replay targets. Programmatic arithmetic labels. 3204 eligible two-digit training pairs (sampled, not exhaustive), 64 held-out pairs with two operations each, excluding Sprint 25 test pairs. Evaluation always presents smaller number first, so order robustness is untested.

| Metric | Base | Widened and trained |
|---|---:|---:|
| Previous digit comparison exact /90 | 69 | 78 |
| Fresh two-digit maximum exact /64 | 0 | 0 |
| Fresh two-digit minimum exact /64 | 0 | 0 |
| Chinese retention loss | 1.0668 | .9006 |
| English retention loss | 2.2519 | 1.9076 |
| Code retention loss | 1.3269 | 1.0502 |

First answer token correct: max 31->35/64, min 8->9/64. Two-digit answers encode as two digit tokens plus EOS. This observation does not identify the cause of failure. 77/77 local unit tests passed, checkpoint reload verified. No continued-training control, one seed, reused old-task development test, synthetic retention corpus. Keep as research candidate, not release. No evidence widening caused the gain; no general reasoning, 3B or 256K claims. Weights remain local.

Reproduce: python train27.py --checkpoint PATH_TO_SPRINT26_EXPANDED --out outputs/sprint27 --steps 80

Base SHA256: 69cfd186226a8675105063695f94aaecf760833650fc47457bb4138417be8f5f
Candidate SHA256: 201d9b892f20e5a3b0ccd52f0cff017baf7baa4c2ac91a5beace1fd7cd982b41
