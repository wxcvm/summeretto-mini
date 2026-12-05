# Sprint 06 — arithmetic experiment (historical result summary)

Baseline: Sprint 05, 1,235,456 independent parameters, 6 layers, 192-token context. Seed 606, 40 optimizer steps, 180 training examples, 60 validation, 60 held-number test, 30 new-wording test.

| Metric | Before | After |
|---|---:|---:|
| Held-number answer loss | 4.3294 | 1.9261 |
| New-wording answer loss | 4.6652 | 2.1115 |
| Generated exact answers (held-number subset) | 0/12 | 0/12 |
| Generated exact answers (new-wording subset) | 0/6 | 0/6 |
| Chinese guard loss | 5.8673 | 7.1116 |

Historical checkpoint reload passed. Candidate rejected due to no exact-answer improvement and Chinese regression. Single seed, limited synthetic examples and incomplete historical data provenance. Not evidence of general reasoning or a released v5.0. Original full report and checkpoint are retained locally, not published here.

Baseline checkpoint SHA-256: a95d3de2d814931387f36c8731785d99a7a467906e163dea85ac2775666efa21
