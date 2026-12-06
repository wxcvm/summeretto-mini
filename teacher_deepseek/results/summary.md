# Teacher DeepSeek result summary

## Training runs

| record | seed | steps | base sha | ckpt sha | val loss before -> after | targets | reload |
|---|---:|---:|---|---|---:|---:|---|
| artifacts/c6_seed606/train_c6_seed606.json | 606 | 600 | `a95d3de2d814` | `67c4a80fcaeb` | 5.7238 -> 1.4801 | 159272 | True |
| artifacts/pilot_lr1e4/train_pilot1e4_seed9001.json | 9001 | 400 | `a95d3de2d814` | `17c7e11b548a` | 5.7238 -> 2.3294 | 107215 | True |
| artifacts/pilot_lr3e4/train_pilot3e4_seed9001.json | 9001 | 400 | `a95d3de2d814` | `aa42f3b1e6d2` | 5.7238 -> 1.6882 | 107215 | True |

## Frozen-test evaluations

| record | rows | exact overall | math | code | zh | logic | code AST exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| results/eval_base_sprint05_test_subset.json | 160 | 0/160 | 0 | 0 | 0 | 0 | 0 |
| results/eval_c6_505_step600_test_subset.json | 160 | 36/160 | 7 | 0 | 19 | 10 | 0 |
| results/eval_c6_606_test_subset.json | 160 | 31/160 | 6 | 0 | 16 | 9 | 0 |

## Notes

- Comparison basis: stratified subset, first 10 rows per task (160 rows). Full frozen test has 1,380 rows and is committed.
- Not completed (device power/thermal limit): third seed 707, replay-only control R6, 4-layer capacity control C4.
- The base checkpoint (a95d3de2) never emits EOS, so 80/160 of its outputs are empty.
- Learning-rate pilot (validation only): lr 1e-4 val loss 2.3294 vs lr 3e-4 1.6882 -> lr 3e-4 used.
- Checkpoint SHA-256 and run provenance: results/train_records/, results/c6_505_step600_provenance.json.
- Independent cross-evaluation: work/cross_eval/CROSS_EVAL.md (metric-level accept, handoff needs-work for missing controls).

## Limitations and acceptance (PROTOCOL section 7)

- 1,235,456-parameter experimental model on narrow synthetic suites; not general reasoning, not 7B, not 256K, no community comparison.
- Single machine, CPU, 2 threads; completed seed spread 36 vs 31 exact / 160 (22.5% vs 19.4%).
- Metric-level acceptance rule passes on the stratified subset (22.5%>0; both seeds >= base; no domain drop),
  but the attribution question (new curriculum vs simply more updates) is NOT proven because R6/C4 were aborted.
- Candidate is handed over for cross-evaluation only; not promoted to v5.0.
