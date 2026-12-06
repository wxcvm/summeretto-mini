# Teacher DeepSeek v1 — continued-training report (Summeretto Mini v5.0 Sprint 05)

Date: 2026-12-07 (Asia/Shanghai). Branch: `teacher/deepseek` from `origin/dev`
`47f7a83`. Base: Sprint 05 weight line, 1,235,456 parameters, 6 layers,
context 192, vocabulary 1706, sha256
`a95d3de2d814931387f36c8731785d99a7a467906e163dea85ac2775666efa21`.

**Status: experimental candidate, not a release.** Not the 7B mainline, not
256K context, no community-model comparison. Results are measured on a narrow,
self-authored synthetic suite and are not evidence of general reasoning.

## 1. Summary

Continuing full-parameter training from the Sprint 05 checkpoint on a frozen,
self-authored four-domain curriculum (math, code, Chinese, logic) for 600
optimizer steps (lr 3e-4, batch 16, 25% legacy replay, 2 CPU threads) raised
frozen-test native exact match on a stratified 160-row subset from **0/160
(base) to 36/160 = 22.5% (seed 505)**. The gain is concentrated in tasks whose
answers are short labels or short Chinese words (`math.cmp`, `zh.*`,
`logic.syllogism`, `logic.transitive`). Code generation stayed at **0 AST-exact**
and ordinary arithmetic stayed near zero. The base model was not empty on
purpose: 80/160 of its answers were empty because it emits EOS immediately.

In contrast, the historical Sprint 06/07 arithmetic fine-tunes on the same base
(40/60 steps) reached 0 native correct answers and were rejected. This run's
step budget (600) and four-domain coverage are new, but the result should be
read as *narrow format/short-answer learning*, not as general math, code or
reasoning ability.

## 2. Why this is not a duplicate of Sprint 06/07

See `PROTOCOL.md` §2 and `work/inventory/GAPS.md`. The prior arithmetic
fine-tunes were on the same base and failed; the inventory found no prior
logic-reasoning training, no Chinese comprehension QA training, no native code
AST training on this 6-layer 1.24M line, no truly frozen multi-domain test, and
no multi-seed records. This report is therefore framed as a data-insufficiency
vs capacity question and keeps the historical failure as context.

## 3. Method (as run)

- **Data** (`data/`, all synthetic/self-authored, no third-party text):
  train 9,050 / val 930 / test 1,380 rows over 16 task families. Test was
  generated first, is marked `test_frozen=true`, and was never read by the
  trainer or used for selection. SHA-256: train
  `387be6dd…c6977`, val `ba0a8119…f32e1`, test `7f9ea02d…b548`.
- **Tokenizer/architecture**: fixed to the checkpoint (682 Han characters + 765
  byte-BPE merges; no vocabulary extension).
- **Objective**: prompt-masked cross-entropy over answer + EOS tokens; 25% of
  each batch is replay text from earlier *training splits only*
  (`replay/legacy_replay.jsonl`, sha256 `4d4d5bad…dd08`, 265 documents).
- **Optimizer**: AdamW, lr 3e-4 chosen by a validation-only pilot (see §4),
  warmup 40, cosine decay, weight decay 0.01, gradient clip 1.0.
- **Step budget**: 600 steps for all completed arms. This is a compute-bounded
  choice (`PROTOCOL.md` §9): the 1,200-step ladder run was stopped at the
  battery/thermal limit; validation loss was still decreasing at step 400
  (1.5599) so the candidate is undertrained rather than overfitted.
- **Evaluation**: deterministic batched greedy decoding, EOS-terminated,
  whitespace-normalised exact match; code completions additionally parsed with
  `ast` and compared by `ast.dump`; teacher-forced masked loss recorded as
  secondary. Full test file committed; comparable numbers use a deterministic
  stratified subset (first 10 rows per task = 160 rows) because the untrained
  base almost never emits EOS and a full 1,380-row pass exceeds the remaining
  device budget. This is a documented deviation (`PROTOCOL.md` §9.4).

## 4. Learning-rate pilot (validation only)

| pilot | steps | final val masked loss | final val token acc | selection |
|---|---:|---:|---:|---|
| lr 1e-4, seed 9001 | 400 | 2.3294 | 0.5597 | — |
| lr 3e-4, seed 9001 | 400 | **1.6882** | 0.6362 | selected |

No test data was read during the pilot. lr 1e-3 was not attempted (4–12× the
historical learning rates; the 3e-4 arm already converged faster).

## 5. Main result — frozen test (stratified 160-row subset)

| arm | steps | exact | math | code | Chinese | logic | code syntax | code AST-exact | empty outputs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base Sprint 05 | 0 | 0/160 (0.0%) | 0/60 | 0/20 | 0/40 | 0/40 | 5/10 | 0/10 | 80/160 |
| C6 seed 505, step 600 | 600 | **36/160 (22.5%)** | 7/60 (11.7%) | 0/20 | 19/40 (47.5%) | 10/40 (25.0%) | 6/10 | 0/10 | 2/160 |
| C6 seed 606, step 600 | 600 | 31/160 (19.4%) | 6/60 | 0/20 | 16/40 | 9/40 | 3/10 | 0/10 | 3/160 |

Two seeds agree on the pattern: seed 505 = 36/160, seed 606 = 31/160
(mean 33.5/160 = 20.9%); both fix the empty-output failure (empty 80 -> 2/3),
both score 0 on code AST. The 606 per-task profile is the same shape
(`math.cmp` 6, `zh.synonym` 7, `zh.antonym` 4, `logic.syllogism` 4,
`logic.transitive` 5, `zh.senttype` 3, `zh.reading` 2, everything else 0).

Per-task exact counts (seed 505, out of 10): `math.add` 0, `math.sub` 0,
`math.mul` 0, `math.cmp` 6, `math.missing` 1, `math.mixed` 0,
`code.complete` 0, `code.eval` 0, `zh.reading` 2, `zh.synonym` 7,
`zh.antonym` 4, `zh.senttype` 6, `logic.seq` 0, `logic.syllogism` 4,
`logic.transitive` 6, `logic.rank` 0.

Interpretation: the model learned output format and short-label/word tasks, and
stopped emitting empty answers (empty 80 → 2). It did **not** learn arithmetic
computation, sequence reasoning, ordering, or code generation at this budget.
This is consistent with a 1.24M-parameter capacity limit for compositional
answers, and it is *not* evidence that the four domains are solved.

## 6. Training curves (validation masked loss)

| run | 100 | 200 | 300 | 400 | 500 | 600 |
|---|---:|---:|---:|---:|---:|---:|
| pilot lr 1e-4 (400 steps) | 2.9034 | 2.5388 | 2.3803 | 2.3294 | — | — |
| pilot lr 3e-4 (400 steps) | — | 1.9365 | 1.7478 | 1.6882 | — | — |
| C6 seed 505 (1,200-step ladder, stopped) | — | 1.9693 | — | 1.5599 | — | ckpt saved, run aborted |
| C6 seed 606 (600 steps) | — | 1.9273 | — | 1.5667 | — | **1.4801** |

The base validation loss on the same val split before training was 5.7238
(token accuracy 0.2227). All training runs used 2 CPU threads, batch 16.

## 7. Reproducibility records

Every completed run writes a JSON record with seed, steps, base/data/replay
SHA-256, supervised-target count, validation history, wall time, peak RSS, output
checkpoint SHA-256 and an exact-reload check (`artifacts/*/train_*.json`).
`tests/test_teacher_pipeline.py` proves two identical 5-step runs produce a
bit-identical checkpoint. Data generation is byte-reproducible
(`python src/gen_curriculum.py --check`). Checkpoints are not committed
(`*.pt` ignored); they travel in the private handoff archive.

Artifacts:

- C6 seed 505 step 600: `artifacts/ladder_c6_seed505/teacher_deepseek_c6_seed505_step600.pt`
  (sha256 `65f1eb5ceebd80dd93edca10c6e2774fa1927bf40cd7baa8f2d73109e9b64767`)
- C6 seed 606 step 600: `artifacts/c6_seed606/teacher_deepseek_c6_seed606.pt`
  (sha256 `67c4a80fcaeb4ca46e20fac2bab20f668e85ea41a05e7e5a04189d60e4ce5949`)

## 7a. Independent cross-evaluation

A separate teacher with no shared context implemented its own grader and
re-ran the same stratified subset. It independently reproduced **base 0/160 and
C6 seed 505 36/160 exactly**, verified the three data SHA-256 hashes, the
Sprint 05 base hash, checkpoint metadata (`basesha256`, embedded data hashes),
bitwise state-dict reload equality and cross-process logits equality. Its
report is `work/cross_eval/CROSS_EVAL.md` and is shipped in the handoff package.
The independent verifier also flagged (correctly) that the protocol listed
greedy budgets 10/12/12/32 while the eval script used 8/10/10/24; both grader
and verifier used the same script budgets, and this is recorded as amendment 6
in `PROTOCOL.md`. It additionally verified that the two token budgets give the
same exact counts (36 -> 36, 0 -> 0).

Its verdict is **needs-work on handoff completeness, metric-level accept**
(`work/cross_eval/CROSS_EVAL.md`): numbers reproduce exactly, hashes/leakage/
answer validation pass, but the selected C6-505 checkpoint is a mid-ladder
snapshot without embedded data hashes (provenance record:
`results/c6_505_step600_provenance.json`), the protocol text needed the wording
fixes now applied in `PROTOCOL.md` section 9, and R6/C4 controls are missing, so
the attribution question remains open.
- Eval records: `results/eval_c6_505_step600_test_subset.json`,
  `results/eval_c6_606_test_subset.json`, `results/baseline_sprint05_test_subset.json`

## 8. Not completed (honest limitation list)

1. Third seed (707), replay-only control (R6) and 4-layer capacity control (C4)
   were started but aborted at the device power/thermal limit; no numbers are
   reported for them. This weakens the "new curriculum vs more updates"
   attribution, which the independent teacher treats as open. Seed spread on the
   completed arms is 36 vs 31 exact out of 160 (22.5% vs 19.4%, mean 20.9%,
   range 2.5-3.1 pp).
2. Full 1,380-row test evaluation was not run for every arm; the stratified
   160-row subset is the comparison basis. The full test file is frozen and
   committed for independent re-sampling.
3. No train-exact diagnostic was collected (would separate memorisation from
   generalisation).
4. Legacy historical-suite regression (`src/eval_legacy.py`) was not completed.
5. One seed with 600 steps on a narrow synthetic suite is not evidence of
   general math/code/Chinese/logic ability; the model remains a 1.24M-parameter
   experimental model and v5.0 is not released.

## 9. Handoff decision

The candidate is handed to the second teacher for **independent cross-evaluation**
as an experimental candidate: exact-match on the frozen subset rose from 0/160
to 36/160, with code and arithmetic still at zero. Cross-evaluation should
re-sample the full frozen test, independently re-check train/test leakage and
hashes, and run it against the replay-only question if budget allows.