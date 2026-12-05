# Sprint 35 — 256-token training and arithmetic expressions

Input Sprint 34 candidate SHA256 4c78dbd01d9b61eb4aa8f3c5ebcbebceb59806bb4d7ca8e3a21e99e6103e8b61. 10,287,168 independent parameters. Context 256, 8 AdamW updates, lr .0002, seed 3535, holdout seed 3536, two CPU threads, PyTorch 2.10.0+cpu. Targets: 2048 source, 2048 docstrings, 1152 old language, 64 math, 128 expression. Total 5440. Nine previously used CPython modules for training, inspect and dataclasses for holdout, 739 source and 128 docstring windows in training pool. Source hashes in local results. No source corpus or weights published. Retain applicable PSF license and source notices before distribution.

18 generated expression training examples, coefficients 2,3,5,6,8,9; six held-out expressions with coefficients 4,7 and addition/subtraction/multiplication. Coefficients are held out only for this task, not globally unseen numbers. Restricted AST evaluator from Sprint 34; not arbitrary program execution.

| Metric | Before | After |
|---|---:|---:|
| Prior math exact /90 | 82 | 83 |
| New source correct /1024 | 268 | 277 |
| New source loss | 3.300752 | 3.278048 |
| New docs correct /1024 | 240 | 228 |
| New docs loss | 3.056424 | 3.171945 |
| Old zh loss | .736151 | .739255 |
| Old en loss | 1.728777 | 1.774220 |
| Old code loss | .982545 | 1.196450 |
| Expression admissible /6 | 4 | 0 |
| Expression correct /6 | 0 | 0 |

97/97 local tests passed. Candidate reload matches logits on final source/doc batch. Candidate SHA256 0914c8a34295a15b81738f9542523c2fa9ab5b8f249a5aa69df940fd8211b03a. No promotion: retention and expression regressions. Single seed, eight steps, no matched control, small evaluation set, repeated development math benchmark. No general programming claim. 256-token training is not 256K effective context. No 3B capability. Keep prior research checkpoints intact.

Reproduce: python pretrain35.py --checkpoint PATH_TO_SPRINT34 --out outputs/sprint35 --steps 8
