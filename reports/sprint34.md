# Sprint 34 — 128-token continued pretraining and expression execution

Input: Sprint 33 candidate SHA256 fe2c8bc8614eb5ead59f12e4d1f8d83be8a17a4564245f70757dea020784a4c0. Actual independent parameters 10287168. Context increased from 96 to 128 for real training. Local Python 3.13.5, PyTorch 2.10.0+cpu, two threads. 12 AdamW updates, lr .0002, seed 3434 and holdout seed 3435. Targets: 1536 source, 1536 docstring, 1728 language replay, 96 arithmetic rehearsal. Replay weight 1, arithmetic weight .5. Nine local CPython train modules, two previously unused evaluation modules (random and pprint). 1484 code windows and 301 docstring windows at length 128. Same local Python license SHA as Sprint 33; source hashes logged in local results. No source files or weights published; license notices and distribution rights need review before release.

| Metric | Before | After |
|---|---:|---:|
| Held-out source loss | 2.772812 | 2.774498 |
| Held-out source correct /1024 | 442 | 409 |
| Held-out docs loss | 2.992373 | 2.978678 |
| Held-out docs correct /1024 | 226 | 240 |
| Old zh loss | .772773 | .736151 |
| Old en loss | 1.931607 | 1.728777 |
| Old code loss | 1.121627 | .982545 |
| Prior math exact /90 | 79 | 82 |
| Restricted expression admissible /6 | 5 | 3 |
| Restricted expression correct /6 | 0 | 0 |

Expression evaluation uses AST allowlist, bounded integer constants, limited node count and only x, plus/minus/multiply, evaluated over five fixed inputs. No arbitrary generated programs executed. These are six small expression completion tests, not general executable code benchmarks. Full local unittest: 95/95 pass. Reload matched trained logits. Candidate SHA256 4c78dbd01d9b61eb4aa8f3c5ebcbebceb59806bb4d7ca8e3a21e99e6103e8b61.

No promotion: new source accuracy and admissible expression count declined despite old-task recovery. Single seed, no matched control, short training and repeated development benchmark. No evidence of 3B or 256K effective context. Next: improve authorized data coverage and train longer, with separately measured semantic and executable outcomes.

Reproduce: python pretrain34.py --checkpoint PATH_TO_SPRINT33 --out outputs/sprint34 --steps 12
