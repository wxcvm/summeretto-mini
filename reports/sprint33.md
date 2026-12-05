# Sprint 33 — CPython continued pretraining

Base: Sprint 31 weighted checkpoint SHA256 42a865ad53a11442f7f7983dabec808155eaf4ebd2b46e9845a6ee0b09b29fbb. 10287168 parameters, PyTorch 2.10.0+cpu, 2 threads. 24 AdamW updates, lr .0003, seed 3333, test-window seed 3334. Train context 96 (previous 48). 2304 code + 2304 docstring + 3456 synthetic replay target tokens. No teacher-generated labels. Local Python 3.13.5 distribution, local LICENSE.txt SHA256 78b12c3a81360b357002334f0e70ea0e92eebf7a9b358805c03c48484945f3bb. Python Software Foundation license and accompanying notices must be retained as applicable; no source corpus or weights committed. Source provenance from local installation; upstream reference https://github.com/python/cpython/tree/v3.13.5/Lib (exact local file hashes in experiment results). Distribution rights and source-specific notices should be reviewed before publishing weights.

Train modules: bisect, heapq, textwrap, functools, statistics, copy. Held-out modules: fractions, calendar, difflib. 1625 code and 382 docstring windows in training pool (sampled, not exhausted). 16 sampled test windows each, 1536 target tokens each. Code includes docstrings, so categories may overlap. Module-disjoint does not imply near-duplicate-free.

| Metric | Before | After |
|---|---:|---:|
| Held-out code loss | 4.480838 | 3.130361 |
| Held-out code next-token correct /1536 | 255 | 506 |
| Held-out docstring loss | 4.443752 | 3.264287 |
| Held-out docstring next-token correct /1536 | 239 | 348 |
| Old zh loss (384 tokens) | .787326 | .772773 |
| Old en loss (384 tokens) | 1.620905 | 1.931607 |
| Old code loss (384 tokens) | .874316 | 1.121627 |
| Old math exact /90 | 81 | 79 |

92/92 local tests passed. Candidate reload matches trained outputs on probe batch. Candidate SHA256 fe2c8bc8614eb5ead59f12e4d1f8d83be8a17a4564245f70757dea020784a4c0. Retain as experimental only due to retention regression. One seed, no matched control, tiny test sample, next-token metrics do not establish executable code generation, general proficiency or long-context retrieval. No 3B or 256K validation.

Reproduce with trusted local checkpoint and matching CPython installation:
python pretrain33.py --checkpoint PATH_TO_SPRINT31 --out outputs/sprint33 --steps 24
python -m unittest discover -s tests
