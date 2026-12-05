# Sprint 20 — conflict-aware structured memory

Deterministic exact-key memory with immutable facts and source labels, duplicate elimination, three explicit outcomes (found, missing, conflict). Conflicting values are not silently overwritten. No neural training.

Local: Python, PyTorch 2.10.0+cpu, OMP/MKL threads 2. All 49 unit tests passed (5 new). Seeded synthetic probe: seeds 2001 and 2002, 8/128/4096 distractors, 32 cases for each of three statuses per seed and length. 576 total cases.

| Status | Exact memory | Last-write baseline | Evidence set match |
|---|---:|---:|---:|
| Found | 192/192 | 192/192 | 192/192 |
| Missing | 192/192 | 192/192 | 192/192 |
| Conflict | 192/192 | 0/192 | 192/192 |
| Total | 576/576 | 384/576 | 576/576 |

Reproduce: python probe20.py --out outputs/sprint20.json

This is a constructed specification test, not an independent semantic benchmark. The baseline cannot express conflicts by design. Source labels are supplied by callers, not independently authenticated; agreement is not proof of truth. No semantic matching, temporal revision, persistent storage or language model integration. No weights changed. Next: controlled persistence and evidence-grounded response integration with separate end-to-end evaluation.
