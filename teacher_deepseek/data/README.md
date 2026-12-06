# teacher/deepseek 课程数据（全部合成，无第三方文本）

本目录由 `src/gen_curriculum.py` 确定性生成，纯标准库、无联网、无可变输入。
所有题目由本仓库自撰模板 + 程序化参数实例化生成；答案在生成时由程序计算并断言，
不引用任何第三方数据集的文本，因此没有版权/许可问题。

## 文件

| 文件 | 条数 | sha256 |
| --- | --- | --- |
| `test.jsonl` | 1380 | `7f9ea02df8030bf70cd723dbcd31fa3c2c8d088e3e5acfb92919b6f1d843b548` |
| `val.jsonl` | 930 | `ba0a8119344b9e3923687b8a9f7d9b4b6975933ac9953639ae53dd1c1b2f32e1` |
| `train.jsonl` | 9050 | `387be6ddcb0f9e0867ce7a20e880b75923e768dfe3a3c62edf0f160de22c6977` |
| `manifest.json` | - | 每文件哈希、条数、token 统计、生成配置 |

## 格式

每条一行 JSON：`{"id","domain","task","prompt","target","meta"}`。
训练拼接：`BOS + encode(prompt) + encode(target) + EOS`，只对 target/EOS 计 loss。
token 上限：`len(encode(prompt)) + len(encode(target)) + 2 <= 170`（context 192）。

* math / zh / logic / code.eval：prompt 以 `\nA:` 结尾，target 只含答案正文。
* code.complete：prompt 是原始代码前缀（以缩进结尾），target 是补全行（以 `\n` 结尾）；
  `meta.prompt_src` + `meta.func_src` 供 AST 校验（`ast.parse(prompt+target)`）。

## 四域任务分布

| domain | task | train | val | test |
| --- | --- | --- | --- | --- |
| math | `math.add` | 450 | 40 | 60 |
| math | `math.sub` | 400 | 40 | 60 |
| math | `math.mul` | 200 | 30 | 60 |
| math | `math.cmp` | 400 | 40 | 60 |
| math | `math.missing` | 400 | 40 | 60 |
| math | `math.mixed` | 400 | 40 | 60 |
| code | `code.complete` | 1100 | 100 | 170 |
| code | `code.eval` | 1100 | 100 | 170 |
| zh | `zh.reading` | 1000 | 100 | 85 |
| zh | `zh.synonym` | 400 | 60 | 85 |
| zh | `zh.antonym` | 400 | 60 | 85 |
| zh | `zh.senttype` | 300 | 60 | 85 |
| logic | `logic.seq` | 800 | 60 | 85 |
| logic | `logic.syllogism` | 550 | 50 | 85 |
| logic | `logic.transitive` | 600 | 50 | 85 |
| logic | `logic.rank` | 550 | 60 | 85 |

| split | 合计 |
| --- | --- |
| test | 1380 |
| val | 930 |
| train | 9050 |

## 数据源与答案正确性

* math：`a+b`、`a-b`、`a*b`（1..12 乘法表）、比较（`>`/`<`/`=`）、
  缺项 `a+?=c`、两步混合；答案用 Python 表达式/等式程序校验，`meta.expr` 可复算。
* code：`complete` 为目标补全行，`ast.parse(prompt+target)` 必须成功且函数可执行；
  `eval` 给函数源码 + 调用求输出，`meta.call`/`meta.answer` 可执行复核。
* zh：短阅读（数量/地点/时间/是非/比较）、同义/反义、句子类型（问/说）；
  只用 tokenizer 的 682 个 Han 字白名单，答案 <= 6 字，证据句在 `meta.evidence`。
* logic：数列下一项（等差/交替/等比）、三段论是非、传递关系、排位；
  答案由实例数据程序推导（`meta.rule`/`meta.given`/`meta.answer`）。

## split 隔离与冻结

生成顺序固定为 `test -> val -> train`：test 先落盘即冻结，train/val 生成时跳过任何
已出现在 test（或对方）的实例 key 与 `prompt+target` 文本。实例池也按 split 划分：
* math 数值实例按实例 key 的 SHA-256 桶划分（test/val/train 桶区间互斥）；
* code / zh / logic 使用 split 私有词表（函数名、人名、物品、地点、时间、同/反义对），
  同一实例不会跨 split 复用；闭集任务（如数列）按 key 去重后先给 test。

生成时断言：test 文本不在 train、val 文本不在 train，文件内无重复文本/ID。
`tests/test_no_leakage.py` 会从磁盘重新检查全部约束，并核对 test 文件哈希未被改动。
test 集自首次生成后即冻结，不得用于调参；val 仅用于选 checkpoint。

## 泄漏检查结果（生成时）

```json
{
  "text_overlap_train_test": 0,
  "text_overlap_val_test": 0,
  "text_overlap_train_val": 0,
  "id_overlap_train_test": 0,
  "duplicate_texts_train": 0,
  "duplicate_texts_val": 0,
  "duplicate_texts_test": 0
}
```

## token 统计

| split | min | p50 | mean | p95 | max |
| --- | --- | --- | --- | --- | --- |
| test | 13 | 32 | 36.573 | 68 | 77 |
| val | 13 | 32 | 35.977 | 68 | 79 |
| train | 13 | 33 | 37.937 | 70 | 75 |

## 已知取舍（682 字白名单限制）

tokenizer 只认 682 个 Han 字，其余汉字每个退化为 3 个 byte token，故本数据集：
* 数字一律用 ASCII（中文数词 三/四/五/六/七/八/九/百/千/万 不在白名单）；
* 疑问句式避开 吗/呢/谁/哪/什么/怎么，改用 `对还是错?`、`A还是B?`、`几个?`、`是否`；
* 部分常用词不可用（花、苹果、学校、医院、商店、中午、高、快、黑、红、蓝、黄、假 等），
  阅读/逻辑题改用白名单内可写通顺的词（球/书/笔/杯/伞/猫/狗/鸟/山/湖/海/桥/院子/公园…）；
* 中文答案限定 1..6 个白名单字（如 对/错/问/说/人名/单字反义），不做长句生成。
若后续需要更丰富的中文，需扩展 tokenizer 的 Han 字符表后重新生成（会改变哈希）。

## 复现

```bash
python3 src/gen_curriculum.py          # 重新生成 data/（字节级可复现）
python3 src/gen_curriculum.py --check  # 校验磁盘数据与生成器输出一致
python3 -m unittest discover -s tests  # 泄漏/格式/token/AST 校验
```

生成配置：

```json
{
  "seeds": {
    "test": 1592598647,
    "val": 3237998099,
    "train": 1592590402
  },
  "max_tokens": 170,
  "bucket_plans": {
    "math.add": [
      8,
      8
    ],
    "math.sub": [
      8,
      8
    ],
    "math.mul": [
      22,
      10
    ],
    "math.cmp": [
      8,
      8
    ],
    "math.missing": [
      8,
      8
    ],
    "math.mixed": [
      8,
      8
    ]
  },
  "split_generation_order": [
    "test",
    "val",
    "train"
  ]
}
```
