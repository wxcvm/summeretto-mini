# Teacher DeepSeek — continued training branch for Summeretto Mini v5.0 Sprint 05

Second-teacher work on the tiny v5.0 experimental line. Everything in this
directory is new research on the `teacher/deepseek` branch; `main` and `dev` are
untouched, and the Sprint 05 base weight is never overwritten.

**Status: experimental result, not a release.** Not the 7B mainline, not 256K
context, no community-model comparison. See `PROTOCOL.md` for the pre-registered
plan and `reports/teacher-deepseek-v1.md` for measured results and limitations.

## What is here

| path | contents |
|---|---|
| `PROTOCOL.md` | pre-registered arms, selection rules, evaluation rules |
| `data/` | frozen self-authored curriculum: train 9,050 / val 930 / test 1,380, 4 domains (math, code, Chinese, logic), 16 task families, with SHA-256 manifest and leakage tests |
| `src/gen_curriculum.py` | deterministic data generator (`--check` reproduces the frozen files byte for byte) |
| `src/train_teacher.py` | continued-training harness (fixed seed/threads, prompt-masked loss, optional replay, freeze checks, reload check, full run record) |
| `src/eval_teacher.py` | frozen-test evaluation: batched deterministic greedy decoding, exact match, code AST check, teacher-forced loss |
| `src/eval_legacy.py` | secondary regression diagnostics on the historical (contaminated) sets |
| `src/prepare_legacy_replay.py` | builds the local-only replay file from earlier **training splits** |
| `src/summarize_results.py` | collects run/eval records into `results/summary.{json,md}` |
| `tests/` | leakage tests (data), end-to-end pipeline + bit-identical reproducibility test |
| `results/` | every metric record referenced by the report |
| `artifacts/` | local checkpoints (git-ignored, `*.pt`); shipped only in the private handoff |

## Base and provenance

- Base: `checkpoints/sprint05.pt` from the teacher handoff package
  (`summeretto-mini-sprint06-repo.zip`), sha256
  `a95d3de2d814931387f36c8731785d99a7a467906e163dea85ac2775666efa21`,
  1,235,456 parameters, 6 layers, context 192, vocabulary 1706.
- It is byte-identical to `expanded6.pt` and to `sprint05/expanded6.pt`, and its
  hash matches `reports/sprint06.md`. Historical checkpoints were audited in
  `work/inventory/CHECKPOINTS.md`.
- Tokenizer is fixed to the checkpoint's own 682 Han characters + byte BPE; no
  vocabulary change in this experiment.

## Reproduce

```sh
python -m pip install torch==2.10.0 numpy          # CPU, original project version
cd teacher_deepseek
python -m unittest discover -s tests               # data + pipeline tests
python src/gen_curriculum.py --check               # byte-identical data
python src/prepare_legacy_replay.py \
    --legacy-dir <handoff>/legacy --out replay/legacy_replay.jsonl
python src/train_teacher.py --base <path>/sprint05.pt --data-dir data \
    --replay-file replay/legacy_replay.jsonl --out-dir artifacts/c6_seed606 \
    --seed 606 --steps 600 --batch-size 16 --lr 3e-4 --warmup 40 \
    --threads 2 --replay-frac 0.25 --tag c6
python src/eval_teacher.py --ckpt artifacts/c6_seed606/teacher_deepseek_c6_seed606.pt \
    --data data/test.jsonl --out results/eval_c6_606_test_subset.json \
    --limit-per-task 10 --threads 2
```

Data and metric records are committed. Checkpoints are deliberately not
committed (`*.pt` is ignored) because the archive has no cleared distribution
license; they are part of the private handoff package only.