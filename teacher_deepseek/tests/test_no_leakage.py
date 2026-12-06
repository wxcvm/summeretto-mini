#!/usr/bin/env python3
"""Leakage / format / verifiability tests for the teacher/deepseek curriculum.

Run from the ``teacher_deepseek`` directory::

    python3 -m unittest discover -s tests -v

The suite re-checks the frozen data on disk (it does not trust the generator):

* train/val/test files parse as JSONL and match the manifest hashes/counts;
* the test split is frozen: its sha256 is the one recorded in ``manifest.json``;
* no test prompt+target text (or id) appears in train/val, and vice versa;
* every prompt/target is within the 170-token trainer budget and contains only
  whitelisted non-ASCII characters (682 Han chars + CJK punctuation);
* math answers can be recomputed from ``meta``, code completions are valid
  Python after ``prompt+target`` and the functions execute, code.eval outputs
  can be reproduced by executing ``meta.func_src``/``meta.call``;
* the generator is deterministic: a fresh subprocess run into a temp dir
  reproduces every file byte-for-byte.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent                      # teacher_deepseek
SRC = ROOT / "src"
DATA = ROOT / "data"
GENERATOR = SRC / "gen_curriculum.py"
TOKENIZER_PATH = ROOT.parent.parent / "work" / "baseline" / "tokenizer_sprint05.json"

sys.path.insert(0, str(SRC))
import gen_curriculum as gen  # noqa: E402

SPLITS = ("train", "val", "test")
TASKS = tuple(gen.TASK_ORDER)
DOMAINS = {"math", "code", "zh", "logic"}
A_TASKS = {t for t in TASKS if t != "code.complete"}
COMPLETE_TASKS = {"code.complete"}
STATE = {}


def _load():
    if STATE:
        return STATE
    records = {}
    for split in SPLITS:
        path = DATA / ("%s.jsonl" % split)
        items = []
        with open(path, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                line = line.rstrip("\n")
                if not line:
                    raise AssertionError("%s:%d empty line" % (path.name, lineno))
                items.append(json.loads(line))
        records[split] = items
    with open(DATA / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    tokenizer = gen.load_tokenizer(TOKENIZER_PATH)
    gen.set_whitelist(tokenizer.chars)
    STATE.update(records=records, manifest=manifest, tokenizer=tokenizer)
    return STATE


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _text(sample):
    return sample["prompt"] + "\x00" + sample["target"]


class ManifestAndCounts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _load()
        cls.records = STATE["records"]
        cls.manifest = STATE["manifest"]

    def test_files_and_manifest_hashes(self):
        for split in SPLITS:
            info = self.manifest["splits"][split]
            path = DATA / ("%s.jsonl" % split)
            self.assertTrue(path.is_file(), path)
            self.assertEqual(_sha256(path), info["sha256"],
                             "%s hash changed since manifest was written" % path.name)
            self.assertEqual(len(self.records[split]), info["count"])
            self.assertEqual(len(self.records[split]), self.manifest["counts"][split])

    def test_manifest_identity(self):
        self.assertEqual(self.manifest["format"], "summeretto-teacher-deepseek-curriculum-v1")
        self.assertEqual(self.manifest["generator_sha256"], _sha256(GENERATOR),
                         "manifest is stale: regenerate after editing the generator")
        self.assertEqual(self.manifest["tokenizer"]["sha256"], _sha256(TOKENIZER_PATH))
        self.assertEqual(self.manifest["tokenizer"]["han_whitelist"], 682)
        self.assertEqual(self.manifest["max_tokens"], 170)
        self.assertEqual(self.manifest["tokenizer"]["context"], 192)
        self.assertTrue(self.manifest["config"]["test_frozen"])
        self.assertEqual(set(self.manifest["seeds"]), set(SPLITS))

    def test_split_sizes(self):
        train = len(self.records["train"])
        val = len(self.records["val"])
        test = len(self.records["test"])
        self.assertTrue(8000 <= train <= 15000, train)
        self.assertTrue(500 <= val <= 1000, val)
        self.assertTrue(1200 <= test <= 1600, test)

    def test_test_profile(self):
        test = self.records["test"]
        for domain in DOMAINS:
            n = sum(1 for s in test if s["domain"] == domain)
            self.assertTrue(300 <= n <= 400, "%s has %d test samples" % (domain, n))
        for task in TASKS:
            n = sum(1 for s in test if s["task"] == task)
            self.assertGreaterEqual(n, 40, "%s has only %d test samples" % (task, n))
            # task naming must stay stable for per-task reporting
            self.assertIn(task.split(".")[0], DOMAINS)

    def test_train_val_cover_every_task(self):
        for split, minimum in (("train", 100), ("val", 20)):
            for task in TASKS:
                n = sum(1 for s in self.records[split] if s["task"] == task)
                self.assertGreaterEqual(n, minimum,
                                        "%s/%s only %d samples" % (split, task, n))

    def test_leakage_report_in_manifest(self):
        report = self.manifest["leakage"]
        for key in ("text_overlap_train_test", "text_overlap_val_test",
                    "text_overlap_train_val", "id_overlap_train_test",
                    "duplicate_texts_train", "duplicate_texts_val",
                    "duplicate_texts_test"):
            self.assertEqual(report[key], 0, key)


class Isolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = _load()["records"]

    def test_no_text_overlap_between_splits(self):
        sets = {split: {_text(s) for s in self.records[split]} for split in SPLITS}
        for a, b in (("train", "test"), ("val", "test"), ("train", "val")):
            overlap = sets[a] & sets[b]
            self.assertFalse(overlap, "%d shared texts between %s and %s: %r"
                             % (len(overlap), a, b, list(overlap)[:3]))

    def test_no_duplicate_text_within_split(self):
        for split in SPLITS:
            texts = [_text(s) for s in self.records[split]]
            self.assertEqual(len(texts), len(set(texts)),
                             "%s contains duplicate prompt+target texts" % split)

    def test_test_ids_do_not_appear_in_train_or_val(self):
        test_ids = {s["id"] for s in self.records["test"]}
        for split in ("train", "val"):
            other = {s["id"] for s in self.records[split]}
            self.assertFalse(test_ids & other,
                             "test ids leaked into %s" % split)

    def test_ids_unique_and_stable_prefix(self):
        seen = set()
        for split in SPLITS:
            for sample in self.records[split]:
                sid = sample["id"]
                self.assertNotIn(sid, seen, "duplicate id %s" % sid)
                seen.add(sid)
                self.assertTrue(sid.startswith(split + "-"), sid)
                self.assertRegex(sid, r"^(train|val|test)-(math|code|zh|logic)-[a-z]+-\d{5}$")

    def test_test_file_not_referenced_by_training_scripts(self):
        """The frozen test split must only be read by the eval path."""
        train_script = ROOT / "src" / "train_teacher.py"
        if train_script.exists():
            source = train_script.read_text(encoding="utf-8")
            self.assertNotIn("test.jsonl", source,
                             "train script must not read the frozen test split")


class FormatAndBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        state = _load()
        cls.records = state["records"]
        cls.tok = state["tokenizer"]

    def test_sample_schema(self):
        required = {"id", "domain", "task", "prompt", "target", "meta"}
        for split in SPLITS:
            for sample in self.records[split]:
                self.assertEqual(set(sample), required)
                self.assertIsInstance(sample["meta"], dict)
                self.assertTrue(sample["prompt"])
                self.assertTrue(sample["target"])
                self.assertIn(sample["domain"], DOMAINS)
                self.assertIn(sample["task"], TASKS)
                self.assertEqual(sample["domain"], sample["task"].split(".")[0])

    def test_prompt_and_target_shape(self):
        for split in SPLITS:
            for sample in self.records[split]:
                task = sample["task"]
                prompt, target = sample["prompt"], sample["target"]
                if task in A_TASKS:
                    self.assertTrue(prompt.endswith("\nA:"),
                                    "%s prompt must end with '\\nA:': %r"
                                    % (task, prompt[-30:]))
                else:
                    self.assertTrue(prompt.endswith("    "),
                                    "%s prompt must end with indentation: %r"
                                    % (task, prompt[-30:]))
                    self.assertTrue(target.endswith("\n"),
                                    "%s target must end with newline" % task)
                    self.assertIn("return", target)
                if task.startswith(("math.", "zh.", "logic.")):
                    self.assertNotIn("\n", target.strip(), "%s target must be one line" % task)

    def test_token_budget(self):
        for split in SPLITS:
            for sample in self.records[split]:
                cost = (self.tok.n_tokens(sample["prompt"])
                        + self.tok.n_tokens(sample["target"]) + 2)
                self.assertLessEqual(cost, gen.MAX_TOKENS,
                                     "%s/%s exceeds budget: %r"
                                     % (split, sample["task"], sample["prompt"][:80]))
                self.assertLess(cost, 192)

    def test_whitelist_only_non_ascii(self):
        chars = set(self.tok.chars)
        for split in SPLITS:
            for sample in self.records[split]:
                text = sample["prompt"] + sample["target"]
                for ch in text:
                    if ord(ch) > 127:
                        self.assertIn(ch, chars,
                                      "non-whitelisted char %r in %s/%s"
                                      % (ch, split, sample["task"]))

    def test_code_complete_ast_and_execution(self):
        for split in SPLITS:
            for sample in self.records[split]:
                if sample["task"] != "code.complete":
                    continue
                meta = sample["meta"]
                self.assertEqual(meta["kind"], "complete")
                self.assertEqual(meta["prompt_src"], sample["prompt"])
                self.assertEqual(meta["func_src"], sample["prompt"] + sample["target"])
                full = ast.parse(sample["prompt"] + sample["target"])
                ref = ast.parse(meta["func_src"])
                self.assertEqual(ast.dump(full), ast.dump(ref))
                namespace = {}
                exec(compile(meta["func_src"], "<test>", "exec"), namespace)  # nosec
                names = [n for n in namespace if not n.startswith("__")]
                self.assertEqual(len(names), 1, names)
                self.assertTrue(callable(namespace[names[0]]))

    def test_code_eval_output_reproducible(self):
        for split in SPLITS:
            for sample in self.records[split]:
                if sample["task"] != "code.eval":
                    continue
                meta = sample["meta"]
                self.assertEqual(meta["kind"], "eval")
                self.assertTrue(sample["prompt"].startswith(meta["func_src"]))
                self.assertTrue(sample["prompt"].endswith("\nA:"))
                namespace = {}
                exec(compile(meta["func_src"], "<test>", "exec"), namespace)  # nosec
                got = eval(meta["call"], dict(namespace))  # nosec
                self.assertEqual(str(got), sample["target"],
                                 "code.eval answer mismatch for %r" % meta["call"])

    def test_math_meta_recomputable(self):
        for split in SPLITS:
            for sample in self.records[split]:
                task = sample["task"]
                if not task.startswith("math."):
                    continue
                expr = sample["meta"]["expr"]
                answer = sample["meta"]["answer"]
                if task in ("math.add", "math.sub", "math.mul", "math.mixed"):
                    self.assertEqual(eval(expr), int(answer), expr)  # nosec
                elif task == "math.cmp":
                    self.assertIn(answer, (">", "<", "="))
                    self.assertEqual(expr, expr.strip())
                    match = re.fullmatch(r"(-?\d+) (==|[<>]) (-?\d+)", expr)
                    self.assertIsNotNone(match, expr)
                    expected_sym = "==" if answer == "=" else answer
                    self.assertEqual(match.group(2), expected_sym)
                    self.assertTrue(eval(expr), expr)  # nosec
                elif task == "math.missing":
                    match = re.fullmatch(r"(\d+) \+ (\d+) = (\d+)", expr)
                    self.assertIsNotNone(match, expr)
                    a, m, c = (int(g) for g in match.groups())
                    self.assertEqual(a + m, c)
                    self.assertEqual(str(m), answer)
                else:
                    self.fail("unexpected math task %s" % task)

    def test_logic_meta_recomputable(self):
        for split in SPLITS:
            for sample in self.records[split]:
                task = sample["task"]
                if not task.startswith("logic."):
                    continue
                meta = sample["meta"]
                for key in ("rule", "given", "answer"):
                    self.assertIn(key, meta)
                answer = meta["answer"]
                if task == "logic.seq":
                    nums = [int(x) for x in meta["given"].split(", ")]
                    rule = meta["rule"]
                    if rule.startswith("arithmetic step "):
                        step = int(rule.rsplit(" ", 1)[1])
                        self.assertTrue(all(nums[i + 1] - nums[i] == step
                                            for i in range(len(nums) - 1)))
                        self.assertEqual(str(nums[-1] + step), answer)
                    elif rule.startswith("geometric x"):
                        ratio = int(rule.rsplit("x", 1)[1])
                        self.assertTrue(all(nums[i] * ratio == nums[i + 1]
                                            for i in range(len(nums) - 1)))
                        self.assertEqual(str(nums[-1] * ratio), answer)
                    elif rule.startswith("alternating "):
                        parts = rule.split()
                        s1 = int(parts[1].lstrip("+"))
                        s2 = abs(int(parts[2]))
                        diffs = [nums[i + 1] - nums[i] for i in range(len(nums) - 1)]
                        for i, d in enumerate(diffs):
                            self.assertEqual(d, s1 if i % 2 == 0 else -s2)
                        nxt = s1 if (len(nums) - 1) % 2 == 0 else -s2
                        self.assertEqual(str(nums[-1] + nxt), answer)
                    else:
                        self.fail("unknown logic.seq rule %r" % rule)
                elif task in ("logic.syllogism", "logic.transitive"):
                    self.assertIn(answer, ("对", "错", "True", "False"))
                elif task == "logic.rank":
                    self.assertTrue(answer and answer in meta["given"], answer)
                else:
                    self.fail("unexpected logic task %s" % task)

    def test_zh_answer_shape(self):
        chars = set(self.tok.chars)
        for split in SPLITS:
            for sample in self.records[split]:
                task = sample["task"]
                if not task.startswith("zh."):
                    continue
                answer = sample["target"]
                self.assertLessEqual(len(answer), 6, answer)
                for ch in answer:
                    if ord(ch) > 127:
                        self.assertIn(ch, chars, "answer uses %r" % ch)
                if task == "zh.senttype":
                    self.assertIn(answer, ("问", "说"))
                if task in ("zh.reading", "zh.synonym", "zh.antonym"):
                    self.assertIn("evidence", sample["meta"])
                    self.assertTrue(sample["meta"]["evidence"])

    def test_meta_is_compact(self):
        for split in SPLITS:
            for sample in self.records[split]:
                blob = json.dumps(sample["meta"], ensure_ascii=False)
                self.assertLess(len(blob), 900, "meta too large: %r" % blob[:120])


class Determinism(unittest.TestCase):
    def test_regeneration_is_byte_identical(self):
        records = _load()["records"]
        manifest = _load()["manifest"]
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(GENERATOR), "--out", tmp],
                cwd=str(ROOT), capture_output=True, text=True, timeout=600)
            self.assertEqual(proc.returncode, 0,
                             "generator failed: %s\n%s" % (proc.stdout, proc.stderr))
            for name in ("train.jsonl", "val.jsonl", "test.jsonl", "manifest.json", "README.md"):
                fresh = Path(tmp) / name
                self.assertTrue(fresh.is_file(), name)
                self.assertEqual(fresh.read_bytes(), (DATA / name).read_bytes(),
                                 "%s is not reproducible from the generator" % name)
        # sanity: the in-memory records loaded from disk agree with the manifest
        for split in SPLITS:
            self.assertEqual(len(records[split]), manifest["counts"][split])


if __name__ == "__main__":
    unittest.main(verbosity=2)
