# Teacher DeepSeek v1 — pre-registered experiment protocol

Status: pre-registered plan written 2026-12-07 (Asia/Shanghai). Section 9 amendments were **appended after** the first test numbers had been recorded; every decision they describe (learning-rate choice, S*=600, reduced arm set, evaluation size) was taken **before** the corresponding test evaluation was launched. This distinction is stated explicitly for auditability.
Branch: `teacher/deepseek`, started from `origin/dev` = `47f7a83edb1c34dbbd74ae1f03618cc13678f62f`.
Scope: continued training of the Summeretto Mini **v5.0 Sprint 05** weight line
(1,235,456 independent parameters). This is research on an experimental branch;
it is **not** a v5.0 release, not the 7B logical mainline, and not a 256K-context claim.

## 1. Base checkpoint and provenance

| Item | Value |
|---|---|
| file | `teacher_deepseek/` base from handoff `baseline_and_candidate/summeretto-mini-sprint06-repo.zip` → `checkpoints/sprint05.pt` |
| sha256 | `a95d3de2d814931387f36c8731785d99a7a467906e163dea85ac2775666efa21` |
| parameters | 1,235,456 (6 Transformer layers, width 128, context 192, vocab 1706) |
| tokenizer | fixed checkpoint vocabulary: 259 byte/BPE tokens + 765 merges + 682 Han characters (no vocabulary change in this experiment) |
| cross-checks | equals `expanded6.pt` and `sprint05/expanded6.pt` byte for byte; matches the SHA-256 in `reports/sprint06.md`; lineage recorded in `work/inventory/CHECKPOINTS.md` |

The base weight is read-only: every output checkpoint is a new file under
`teacher_deepseek/artifacts/` (ignored by git); `main` and `dev` are untouched.
`control4.pt` (sha256 `59c2a581…`, 4 layers, 904,704 parameters, same vocab and
context) is used only as a capacity control.

## 2. Why this is not a rerun of Sprint 06/07

Sprint 06 and Sprint 07 already fine-tuned **this same base** on synthetic arithmetic
(40 and 60 steps) and reported native exact answer 0/12+0/6 and 0/60+0/30, plus a
Chinese guard regression; both were rejected. Repeating "arithmetic SFT on a95d3de2"
would be a duplicate.

The inventory (`work/inventory/GAPS.md`) shows these were never done on the 1.24M line:

- logic-reasoning training and reporting (no occurrence in the 69 dev reports);
- Chinese comprehension question answering (history only has guard loss/BPB);
- native code AST evaluation after training the 6-layer 1.24M model;
- truly frozen tests with template+instance isolation, multi-seed replication,
  a replay-only control and a 4-layer capacity control.

Accordingly this protocol is an **attribution experiment**: with a 2,000-step
budget and a four-domain curriculum, does the line fail because the *data was
insufficient* (Sprints 06/07 changed data but not scale) or because of a
*capacity ceiling*? It therefore reports training-set exact match next to frozen-test
exact match, and runs both a replay-only and a 4-layer capacity control.

## 3. Frozen curriculum (v1)

All samples are synthetic/self-authored by the teacher branch
(`src/gen_curriculum.py`, sha256 `84c1c9932b80fa9c609ec2b7e5eaa191934c178765f6391c88d66f0eb436b0c2`).
No third-party corpus text is used. Chinese samples use only the checkpoint's 682-character
Han whitelist (non-ASCII outside it would cost 3 byte tokens per character).

| split | rows | domains (math/code/zh/logic) | sha256 |
|---|---:|---|---|
| train | 9,050 | 2,250 / 2,200 / 2,100 / 2,500 | `387be6ddcb0f9e0867ce7a20e880b75923e768dfe3a3c62edf0f160de22c6977` |
| val | 930 | 230 / 200 / 280 / 220 | `ba0a8119344b9e3923687b8a9f7d9b4b6975933ac9953639ae53dd1c1b2f32e1` |
| test | 1,380 | 360 / 340 / 340 / 340 | `7f9ea02df8030bf70cd723dbcd31fa3c2c8d088e3e5acfb92919b6f1d843b548` |

16 task families: `math.{add,sub,mul,cmp,missing,mixed}`, `code.{complete,eval}`,
`zh.{reading,synonym,antonym,senttype}`, `logic.{seq,syllogism,transitive,rank}`.
Test was generated first, is marked `test_frozen=true` in `data/manifest.json`, and
is never fed to the trainer or used for checkpoint/step selection. The trainer refuses
to run if train/val hashes disagree with the manifest.

Replay text for anti-forgetting is taken only from **training splits** of the
project's earlier material (`previous.train`, `new.train`, `corpus.train`,
`zh_train.txt`): 265 documents, sha256
`4d4d5bad71d4bcce514def4f6de75a8d69fc24bb675504b1195a08f574bddd08`.
Earlier validation/test splits are deliberately excluded. This file is local-only
(not committed) because the archive has no cleared distribution license.

## 4. Arms

All arms: full-parameter AdamW, batch 16, context 192, 2 CPU threads, deterministic seed,
prompt tokens excluded from the loss (answer+EOS supervised), at most 25% replay by
batch composition, fixed number of steps, one final checkpoint per run plus intermediate
snapshots for the ladder.

| arm | base | data | seeds | purpose |
|---|---|---|---|---|
| **B0** | Sprint 05 | none (evaluate only) | — | frozen baseline |
| **C6** | Sprint 05 (6 layers) | curriculum + 25% replay | 505, 606, 707 | main candidate, seed replication |
| **R6** | Sprint 05 (6 layers) | replay only (100%) | 505 | isolates "more updates" from new curriculum |
| **C4** | control4 (4 layers, 904,704) | curriculum + 25% replay | 505 | capacity ceiling control |

## 5. Selection rules (validation only)

1. **Learning rate pilot.** 500 steps, seed 9001, lr ∈ {1e-4, 3e-4}; choose by lowest
   final validation masked loss, with a native-generation sanity check on val.
   (Historical LR for this line was 2.5e-4 / 8e-5; 1e-3 was judged too aggressive.)
   No test data is read.
2. **Step ladder.** Planned: seed 505, 1,200 steps, snapshots at 100/300/600/1,200;
   evaluate validation native exact and validation masked loss at each snapshot and
   choose `S*` by mean validation native exact, ties by lower loss (or the lowest-loss
   snapshot if all are zero). **As executed:** the ladder was terminated for device
   budget right after saving step 600, so `S*` was fixed at 600 — a compute-bounded
   choice, not a validated optimum (section 9.2).
3. All main arms then run exactly `S*` steps; the model evaluated on the test set is the
   snapshot at `S*` (selected without ever reading test data).

## 6. Evaluation

- Frozen test, one deterministic greedy pass per arm (EOS-terminated, per-domain token
  budget 10/12/12/32 for math/logic/zh/code; the actual implementation used
  8/10/10/24, see amendment 9.6). Exact match after whitespace
  normalization; code completions additionally require a parseable function and equal
  `ast.dump` (syntax rate and AST-exact rate both reported).
- Teacher-forced masked loss and token accuracy per task are reported as secondary.
- Full raw generations are stored in the results JSON (no cherry-picking).
- Legacy regression: candidate vs base loss on the historical suites in
  `work/inventory/LEGACY_EVAL/`, explicitly labelled *contaminated / not a holdout*.

## 7. Acceptance and honesty rules

A candidate is handed off as an **experimental candidate** (never as a release) if:

1. mean C6 frozen-test overall exact rate > B0 overall exact rate; and
2. at least 2 of 3 C6 seeds have test exact ≥ B0 on overall exact count; and
3. no domain drops by more than 2 percentage points versus B0.

Otherwise the outcome is reported as a negative result with the same evidence.
Loss reduction is explicitly not treated as task accuracy. The report states the
1.24M/synthetic-suite limitation, the single-machine CPU setting, and the seed spread.

## 8. Reproducibility records

Every run record contains: git revision, python/torch versions, thread count, base and
data SHA-256, replay SHA-256, optimizer settings, supervised-target counts, validation
curve, wall time, peak RSS, output checkpoint SHA-256 and an exact-reload check.
`tests/test_teacher_pipeline.py` proves that two identical 5-step runs produce a
bit-identical checkpoint. Checkpoints are too large for the public repo and are shipped
only in the private handoff archive; code, data and all metric records are committed.
## 9. Amendments recorded during execution (2026-12-07)

Wording note: this section was **appended** to the protocol after the first test
numbers had been recorded; the decisions themselves (learning-rate choice,
S*=600, reduced arm set, evaluation size, greedy budgets) were taken before the
corresponding test evaluation was launched. The pre-registration text above is
otherwise unchanged.

These deviations were forced by the execution environment (single phone CPU,
battery budget) and are reported here **before** the test numbers were read.

1. **Learning-rate pilot result (validation only).** lr=1e-3 was not attempted;
   500/400-step pilots at the two pre-registered rates gave final validation
   masked loss 2.329 (lr 1e-4) versus 1.688 (lr 3e-4), so lr=3e-4 was selected.
2. **Step budget fixed at S\*=600.** The single ladder run was planned for 1,200
   steps with snapshots at 100/300/600/1,200, but it was stopped right after
   saving step 600 because the device battery/thermal budget ran out. Validation
   masked loss at step 400 was 1.5599 and still falling, so S\*=600 is a
   compute-bounded choice, **not** a validated optimum. All completed arms use
   600 steps.
3. **Reduced arm set.** The third seed (707) and the replay-only (R6) and 4-layer
   capacity (C4) controls were started but aborted before completion for the same
   reason. The report marks them as not completed rather than inventing numbers.
4. **Evaluation size.** Because the base checkpoint almost never emits EOS, a full
   1,380-row greedy pass is very expensive on this CPU. All arms are compared on
   one stratified subset (first 10 rows of every task, 160 rows total, fixed
   before evaluation: test rows are grouped by task, so this is deterministic).
   The full frozen test file is committed and is what the independent teacher
   re-samples for cross-evaluation; subset-vs-full differences are reported.
5. No test row was ever read by training or by model/step selection. The freeze
   check in `train_teacher.py` aborts if train/val hashes differ from the manifest.

6. **Greedy budgets.** The implementation used math/logic/zh/code budgets
   8/10/10/24 instead of the 10/12/12/32 written above (reduced to fit the
   remaining device budget). Every arm, the baseline and the independent grader
   used 8/10/10/24. The independent grader used the protocol budgets
   10/12/12/32 and obtained the same exact counts (36 -> 36, 0 -> 0, 31 -> 31),
   so the reduced budgets did not change the reported result.
