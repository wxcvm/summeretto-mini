# Sprint 10 — synthetic capacity comparison

Local CPU / PyTorch 2.10.0+cpu. Two freshly initialized 3-layer models, context 96, vocabulary 425, seed 1010. Same 711 synthetic training documents, 90 validation documents and 90 held-out documents. Identical template families, disjoint document strings and number ranges. 80 optimizer steps and 17,558 target tokens per model; selected step 80 on validation loss.

| Metric | Width 64 | Width 128 |
|---|---:|---:|
| Independent parameters | 158656 | 563072 |
| Chinese held-out loss | 2.7674 | 1.0858 |
| English held-out loss | 2.0916 | 1.1345 |
| Code held-out loss | 1.8205 | 0.8665 |
| Exact code completions | 0/6 | 0/6 |

Local tests: 9/9 passed. Run with `python pretrain10.py --steps 80 --out outputs/pretrain10.json`. The cloud workflow archives the JSON report for seven days. No checkpoints saved by this diagnostic, no historical-weight modification. Fixed steps/tokens but unequal compute, single seed and repetitive synthetic templates; no broad reasoning claims. Neither candidate replaces Sprint 05. No v5.0 release.

Corpus SHA-256: 992c483444c87927041a12eed370c2be48d60781b2ec04d1ff3a7c55d6320cee
