# Sprint 07 — arithmetic and replay

CPU experiment; 1,235,456 independent parameters, six layers, 192-token context. Initialized from Sprint 05 (SHA-256 a95d3de2d814931387f36c8731785d99a7a467906e163dea85ac2775666efa21). 60 steps, 27,612 non-masked target tokens; all independent parameters changed; checkpoint reload passed.

| Metric | Before | After |
|---|---:|---:|
| Held-number answer loss | 4.542974 | 2.299840 |
| New-wording answer loss | 4.331526 | 2.640801 |
| Held-number exact | 0/60 | 0/60 |
| New-wording exact | 0/30 | 0/30 |
| Chinese guard loss | 5.867301 | 7.132721 |
| English guard loss | 4.229979 | 4.528997 |
| Code guard loss | 3.035669 | 2.857881 |

**Rejected. Retain Sprint 05.** No improvement in actual accuracy; multilingual guard regressed. Single seed and synthetic task family, not general intelligence evidence.

Reproduction changes to the Sprint 06 experiment: seed 707 (both RNGs), training first operand 6–23, validation 24–26, test and transfer 27–29, inclusive; evaluate all examples (remove ds[::5] subsampling); 60 steps, learning rate 0.00008, 8 QA samples and 6 replay rows per language/code group per batch. Selection by validation loss; best step 60. Candidate format mini_v50_sprint07_arithmetic. Candidate SHA-256 77c541714e395421b8e4d9b0712d8b6039223df00cf99788dec7dbea67e566a2. Weights and complete report retained locally pending provenance audit.

A 5% guard-loss tolerance is a provisional candidate screening threshold, not a v5.0 release criterion.
