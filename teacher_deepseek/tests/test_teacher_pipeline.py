"""End-to-end smoke/reproducibility test for the Teacher DeepSeek pipeline.

Runs a tiny continuation (5 steps) twice with the same seed and asserts that the
two checkpoints are bit-identical, then evaluates one of them on a tiny frozen
test split.  Skipped when PyTorch or the Sprint 05 base checkpoint is missing.

Base checkpoint resolution order:
  1. $SUMMERETTO_BASE_CKPT
  2. /root/workspace/work/baseline/sprint06repo/summeretto-mini/checkpoints/sprint05.pt
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
REPO = PKG.parent
SRC = PKG / "src"
BASE = Path(os.environ.get(
    "SUMMERETTO_BASE_CKPT",
    "/root/workspace/work/baseline/sprint06repo/summeretto-mini/checkpoints/sprint05.pt",
))
PY = sys.executable

MATH_ROWS = [
    ("12+7", "19"), ("8+9", "17"), ("14-5", "9"), ("6*7", "42"),
    ("3+4", "7"), ("15-8", "7"), ("9+6", "15"), ("5*8", "40"),
    ("21+13", "34"), ("18-9", "9"), ("7*3", "21"), ("11+9", "20"),
]
VAL_ROWS = [("4+5", "9"), ("13-6", "7"), ("6*6", "36"), ("9+8", "17")]
TEST_ROWS = [("7+7", "14"), ("12-3", "9"), ("8*4", "32"), ("5+6", "11")]


def write_curriculum(root: Path) -> None:
    def row(i, split, q, a):
        return json.dumps({
            "id": f"{split}.math.add.{i}", "domain": "math", "task": "math.add",
            "prompt": f"Q: {q}=\nA:", "target": a, "meta": {"expr": q, "answer": a},
        }, ensure_ascii=False)

    with open(root / "train.jsonl", "w", encoding="utf-8") as fh:
        for i, (q, a) in enumerate(MATH_ROWS):
            fh.write(row(i, "train", q, a) + "\n")
    with open(root / "val.jsonl", "w", encoding="utf-8") as fh:
        for i, (q, a) in enumerate(VAL_ROWS):
            fh.write(row(i, "val", q, a) + "\n")
    with open(root / "test.jsonl", "w", encoding="utf-8") as fh:
        for i, (q, a) in enumerate(TEST_ROWS):
            fh.write(row(i, "test", q, a) + "\n")
    with open(root / "replay.jsonl", "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"text": "春天来了，河边很安静。", "source": "test"}, ensure_ascii=False) + "\n")
        fh.write(json.dumps({"text": "def add(a, b):\n    return a + b\n", "source": "test"}, ensure_ascii=False) + "\n")


@unittest.skipUnless(BASE.exists(), f"Sprint 05 base checkpoint not found at {BASE}")
class PipelineTest(unittest.TestCase):
    def test_train_twice_and_evaluate(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            data = td / "data"
            data.mkdir()
            write_curriculum(data)
            runs = []
            for k in range(2):
                out = td / f"run{k}"
                cmd = [PY, str(SRC / "train_teacher.py"),
                       "--base", str(BASE), "--data-dir", str(data),
                       "--replay-file", str(data / "replay.jsonl"),
                       "--out-dir", str(out), "--seed", "505", "--steps", "5",
                       "--batch-size", "4", "--warmup", "2", "--val-every", "5",
                       "--val-gen-per-domain", "2", "--threads", "2", "--replay-frac", "0.25"]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                result = json.loads((out / "train_c6_seed505.json").read_text())
                self.assertTrue(result["reload_exact"])
                self.assertEqual(result["base"]["sha256"],
                                 "a95d3de2d814931387f36c8731785d99a7a467906e163dea85ac2775666efa21")
                runs.append(result)
            self.assertEqual(runs[0]["checkpoint"]["sha256"], runs[1]["checkpoint"]["sha256"],
                             "identical seed/steps/data must produce an identical checkpoint")

            out = td / "eval"
            out.mkdir()
            proc = subprocess.run(
                [PY, str(SRC / "eval_teacher.py"),
                 "--ckpt", str(td / "run0" / "teacher_deepseek_c6_seed505.pt"),
                 "--data", str(data / "test.jsonl"), "--out", str(out / "eval.json"),
                 "--threads", "2"],
                capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            res = json.loads((out / "eval.json").read_text())
            self.assertEqual(res["test_data"]["rows"], len(TEST_ROWS))
            self.assertEqual(res["generation"]["overall"]["n"], len(TEST_ROWS))
            self.assertIn("math", res["generation"]["by_domain"])


if __name__ == "__main__":
    unittest.main()