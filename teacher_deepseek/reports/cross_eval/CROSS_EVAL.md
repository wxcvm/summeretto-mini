# Teacher DeepSeek 交叉评测（独立实现）

评测人：cross-evaluator（另一教师视角，独立实现）。日期：2026-12-07 02:2x（Asia/Shanghai）。
被测：`/root/workspace/summeretto-mini`，分支 `teacher/deepseek`，协议 `teacher_deepseek/PROTOCOL.md`。
本评测**没有复用** Lead 的 `src/eval_teacher.py`：采样、贪心解码、空白归一化、exact-match、code AST 校验全部由
`work/cross_eval/independent_eval.py` 独立实现（只 import 仓库 `model.py` 的 `Dense/UnicodeHybrid`，因为这是 checkpoint 格式）。

## 结论：**needs-work**

指标层面：Lead 的 160 条分层子集结果可被独立复现（3 个 ckpt × 16 task 逐项差 0），哈希/泄漏/测试答案校验均通过，
§7 三条验收规则在子集口径通过。剩余问题**均为文档/记录级且大多已在本轮修正**（协议时间线已澄清、步数说明已修正、预算偏差已记录、
选中 ckpt 的 provenance 已补、SUMMARY 已补 base 与未完成说明）；仍待修：§9 开头措辞与第 3 行矛盾、§9.6 关于独立评测预算的表述、
验证集选点结果缺失、SUMMARY 缺 §7 局限/验收结论；**R6/C4 未完成使"课程有效"的归因仍未证明**——这是科学结论层面的缺口，
不影响"候选 > base"这一子集事实。

（若只看"该子集上候选优于 base"这一指标结论：**accept（metric-level）**；作为 handoff 记录：**needs-work**。）

## 1. 独立复跑的核心数字（每 task 前 10 条 = 160 条，与 Lead 同口径）

| checkpoint | 我的 exact | Lead exact | 逐 task 最大差 | code syntax | AST exact | empty |
|---|---:|---:|---:|---:|---:|---:|
| base `sprint05.pt` (a95d3de2) | **0/160** | 0/160 | 0 | 5/10 | 0/10 | 80 |
| C6 seed505 step600 (65f1eb5c) | **36/160 (22.5%)** | 36/160 | 0 | 6/10 | 0/10 | 2 |
| C6 seed606 (67c4a80f) | **31/160 (19.4%)** | 31/160 | 0 | 3/10 | 0/10 | 3 |

逐域 exact（我的复跑 / Lead）：

| checkpoint | math | code | zh | logic |
|---|---:|---:|---:|---:|
| base | 0/60 / 0 | 0/20 / 0 | 0/40 / 0 | 0/40 / 0 |
| C6-505 | 7/60 / 7 | 0/20 / 0 | 19/40 / 19 | 10/40 / 10 |
| C6-606 | 6/60 / 6 | 0/20 / 0 | 16/40 / 16 | 9/40 / 9 |

- 三个 checkpoint × 16 个 task 的 exact 计数**全部一致**（逐 task 差 0；容差 ≤2/task）；505 的 syntax 6/10、AST 0/10、empty 2 与
  606 的 syntax 3/10、empty 3 也一致。overall 排序：C6-505 (22.5%) > C6-606 (19.4%) > base (0%)。
- 我的解码未屏蔽 PAD/BOS（Lead 屏蔽），协议 token 预算 10/12/12/32（Lead 实现 8/10/10/24）：
  我额外记录"用 Lead 预算是否改变 exact"——三个 ckpt 均为 **exact_lead_budget == exact，无影响**；
  生成长度差异（base 679 vs Lead 605、606 385 vs 383、505 375 vs 375 token）只反映预算/终止口径，不影响 exact。
- 结论：Lead 报告的数字不是其脚本口径的产物，换独立实现可逐 task 复现（含 seed 606）。

## 2. 完整性校验（独立脚本 `validate.py`，结果 `checks.json`）

**哈希全部通过**：test `7f9ea02d…`、val `ba0a8119…`、train `387be6dd…`、replay `4d4d5bad…`、
base ckpt `a95d3de2…`；base 与 `work/baseline/sprint05/expanded6.pt` 字节相同。

**train/test 泄漏独立扫描（关键项）**：
- train 中与 test 完全相同的 `prompt+target` 渲染文本：**0**；ID 交集 **0**；test prompt 作为子串出现在 train 文件：**0**；
  test prompt 出现在 replay 文本：**0**；val/test 完全重复：**0**。与 manifest 的 `text_overlap_train_test=0` 一致。
- 看似"高"的两项均非泄漏：train 中有 6429 行 target 等于某个 test target（闭集答案，test 只有 362 个不同答案）；
  524/1380 条 test 与抽样 train 有 20 字符 shingle 重叠，来自共享模板措辞（例：
  test `What is the sum of 9 and 8?` 与 train `What is the sum of 983 and 917?` 共享 `What is the sum of 9`）。
  **未发现实例级泄漏。**

**测试答案独立复核**（从 test.jsonl 重算全部 1380 条）：math 0 错（含 cmp 大小比较、missing 方程求解）、
code.complete AST 0 错、code.eval 执行 0 错、logic `meta.answer` 0 不符。

**可复现性**：step600 与 606 的 state_dict 两次重载按位相等；同一 prompt 的 logits 指纹在两个独立进程间完全一致
（sha256 `f8d28c47…`）。基准与候选的 vocab/层数/context（1706/6/192）一致，`model.parameters()` 均为 1,235,456。

**Checkpoint 元数据**：
- 所有候选 `basesha256` 均为 `a95d3de2…` ✔；C6-606 最终 ckpt 内嵌 train/val/replay 哈希，与期望值逐一相符 ✔。
- 但**被选中的 C6-505 step600 是 ladder 被 `EXIT:143` 终止前保存的中间快照**：`meta` 只有
  `{seed:505, steps:600, tag:c6}`，**没有内嵌 train/val/replay 哈希**，也没有对应训练记录 JSON
  （`artifacts/ladder_c6_seed505/` 只有 3 个 .pt）。溯源只能靠外部 results JSON + PROTOCOL，不满足 §8 的"每个 run record 含 base/data 哈希"。

## 3. 协议偏差核查（是否用 test 训练/选点）——按评测末期更新的文件复核

> 说明：评测收尾时 Lead 更新了文档：`PROTOCOL.md`（02:28:42, sha256 `6ae48ed2…`）、`results/summary.md`
> （02:27:29）、新增 `results/c6_505_step600_provenance.json`。以下按**最新版本**核查（旧版本中发现的时间线问题已被部分修正）。

- **未发现 test 参与训练或选点的证据**：训练日志不含 `data/test.jsonl`；`train_teacher.py` 只从 manifest 取 test 哈希做冻结元数据；
  test 评测记录只有 base/C6-505/C6-606 三条最终报告（不存在"多 step 用 test 挑最好"的记录）。
- 已修正 ✔：
  1. 时间线：协议第 3 行现明确写"§9 amendments were **appended after** the first test numbers had been recorded；决定在各次 test 评测启动前做出"，
     与 mtime（协议 02:28:42 晚于 base 结果 02:14、505 结果 02:17）一致。
  2. 步数：§5 已改为"计划 1,200 步/快照 100,300,600,1200，实际保存 600 后被终止；S*=600 为算力约束、非验证最优"，与日志（`EXIT:143`）一致。
  3. 预算：§9 新增第 6 条，记录实际使用 8/10/10/24（协议 §6 为 10/12/12/32）。
  4. 选中 ckpt 溯源：新增 `results/c6_505_step600_provenance.json`，记录 base/manifest 哈希、训练参数、EXIT:143 与"中间快照 meta 不全"限制。
  5. `results/summary.md` 已补 base 行（0/160）、未完成对照说明（707/R6/C4）与比较口径。
- 仍存在（均为文档/记录级，无指标影响）：
  1. §9 开头仍写 "reported here **before** the test numbers were read"，与第 3 行"appended after"自相矛盾——应统一措辞。
  2. §9.6 称"the independent grader use the same budgets"，与事实不符：本独立评测使用协议预算 10/12/12/32，**逐 task exact 完全相同**
     （三个 ckpt 的 `exact_lead_budget == exact`），建议改为"独立评测使用协议预算，未观察到差异"。
  3. 验证集选点依据未落盘：`results/val_c6_505_step600.json` 不存在（ladder 仅在 200/400 有 val loss 日志），S*=600 完全依赖 §5/§9 自述。
  4. 选中 ckpt 内嵌 `meta` 仍只有 `{seed:505, steps:600, tag:c6}`，且没有 ladder 训练记录 JSON；§8 的"每个 run record 含 base/data 哈希"
     形式上未满足（已由 provenance JSON 外部补偿，交付时应一并打包）。
  5. `summary.md` 仍缺 PROTOCOL §7 要求写明的局限（1.24M/合成数据/单机 CPU/seed spread）与 §7 验收规则结论。
- 验收规则 §7（160 条子集口径）：规则1 22.5%>0 ✔；规则2 两个可用 seed 独立复核为 36、31，均 ≥ base 0 ✔（计划 3 个 seed 仅 2 个）；
  规则3 无域下降（base 全 0）✔ → **子集口径 pass**。
- **归因缺口（重要）**：R6 replay-only 与 C4 4 层对照未产出、第三 seed 707 中止（summary 已注明未完成）。
  因此只能证明"该候选在此子集上优于 base"，**不能区分"新课程有效"与"多训练/replay 有效"**；PROTOCOL 的归因实验未完成，
  研究结论必须限定为相关性/候选优于 base。

## 4. 未完成项

- 全量 1,380 行测试未跑（时间/电量），本报告全部基于 160 条分层子集（与 Lead 同口径，可由脚本复现）。
- R6 / C4 对照、第三 seed、legacy 回归均未跑（未产出或无时间）。
- 未运行仓库 `teacher_deepseek/tests/` 单测（时间）；泄漏/哈希结论来自独立扫描，不依赖 Lead 单测。
- C6-606 已由我独立复跑并逐 task 复核（31/160，与 Lead 一致），第二 seed 的验收规则 2 因此已独立证实（505=36、606=31 均 ≥ base 0）。

## 5. 复现命令

```bash
PY=/root/workspace/venvs/summeretto/bin/python
cd /root/workspace/work/cross_eval
# 160 条子集独立评测（每 task 前 10 条；协议预算）
$PY independent_eval.py --ckpt /root/workspace/work/baseline/sprint06repo/summeretto-mini/checkpoints/sprint05.pt \
    --name base_sprint05_subset10 --per-task 10 --threads 2
$PY independent_eval.py --ckpt /root/workspace/summeretto-mini/teacher_deepseek/artifacts/ladder_c6_seed505/teacher_deepseek_c6_seed505_step600.pt \
    --name c6_505_step600_subset10 --per-task 10 --threads 2
$PY independent_eval.py --ckpt /root/workspace/summeretto-mini/teacher_deepseek/artifacts/c6_seed606/teacher_deepseek_c6_seed606.pt \
    --name c6_606_subset10 --per-task 10 --threads 2
# 哈希/泄漏/答案/元数据/可复现性
$PY validate.py
# 与 Lead 结果文件逐 task 对照 -> cross_eval.json
$PY compare_lead.py
```

产物：`work/cross_eval/independent_eval.py`、`validate.py`、`compare_lead.py`、`checks.json`、`cross_eval.json`、
`results/*.json`（含逐行生成输出，未挑选）。