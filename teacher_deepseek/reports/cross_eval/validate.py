#!/usr/bin/env python3
"""Independent validation checks for the Teacher DeepSeek handoff.

All checks read the shared files directly (no Lead code is imported, except
that checkpoint loading uses the repo's Dense/UnicodeHybrid format classes in
independent_eval.py).  Writes /root/workspace/work/cross_eval/checks.json.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import torch

REPO = Path("/root/workspace/summeretto-mini")
PKG = REPO / "teacher_deepseek"
DATA = PKG / "data"
BASE = Path("/root/workspace/work/baseline/sprint06repo/summeretto-mini/checkpoints/sprint05.pt")
CONTROL4 = Path("/root/workspace/work/baseline/sprint05/control4.pt")
OUT = Path("/root/workspace/work/cross_eval")
PY = "/root/workspace/venvs/summeretto/bin/python"
EXPECT = {
    "data/test.jsonl": "7f9ea02df8030bf70cd723dbcd31fa3c2c8d088e3e5acfb92919b6f1d843b548",
    "data/val.jsonl": "ba0a8119344b9e3923687b8a9f7d9b4b6975933ac9953639ae53dd1c1b2f32e1",
    "data/train.jsonl": "387be6ddcb0f9e0867ce7a20e880b75923e768dfe3a3c62edf0f160de22c6977",
    "replay/legacy_replay.jsonl": "4d4d5bad71d4bcce514def4f6de75a8d69fc24bb675504b1195a08f574bddd08",
}
BASE_SHA = "a95d3de2d814931387f36c8731785d99a7a467906e163dea85ac2775666efa21"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def read_jsonl(p: Path):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> int:
    checks: dict = {}

    # 1. hashes -------------------------------------------------------------
    hashes = {}
    for rel, want in EXPECT.items():
        p = PKG / rel
        got = sha256_file(p) if p.exists() else None
        hashes[rel] = {"path": str(p), "expected": want, "actual": got,
                       "ok": got == want}
    hashes["baseline_sprint05.pt"] = {
        "path": str(BASE), "expected": BASE_SHA,
        "actual": sha256_file(BASE) if BASE.exists() else None,
        "ok": BASE.exists() and sha256_file(BASE) == BASE_SHA}
    checks["hashes"] = hashes

    # 2. leakage scan (independent) ----------------------------------------
    test = read_jsonl(DATA / "test.jsonl")
    train = read_jsonl(DATA / "train.jsonl")
    val = read_jsonl(DATA / "val.jsonl")
    replay = read_jsonl(PKG / "replay" / "legacy_replay.jsonl")
    test_pt = {r["prompt"] + "\x00" + r["target"] for r in test}
    test_p = {r["prompt"] for r in test}
    test_t = {r["target"] for r in test}
    test_ids = {r["id"] for r in test}
    train_full = (DATA / "train.jsonl").read_text(encoding="utf-8")
    val_full = (DATA / "val.jsonl").read_text(encoding="utf-8")
    replay_full = "\n".join(r.get("text", "") for r in replay)

    exact_pt = [r["id"] for r in train if r["prompt"] + "\x00" + r["target"] in test_pt]
    prompt_match = [r["id"] for r in train if r["prompt"] in test_p]
    target_match = [r["id"] for r in train if r["target"] in test_t]
    id_match = [r["id"] for r in train if r["id"] in test_ids]
    substr_prompt = [r["id"] for r in test if r["prompt"] in train_full]
    substr_target = [r["id"] for r in test if r["target"] in train_full and r["task"] not in ("code.eval",)]
    replay_prompt = [r["id"] for r in test if r["prompt"] in replay_full]
    val_exact = [r["id"] for r in val if r["prompt"] + "\x00" + r["target"] in test_pt]
    # 20-char shingle overlap, test vs train (catches near duplicates)
    def shingles(s, k=20):
        return {s[i:i + k] for i in range(0, max(len(s) - k + 1, 1))}
    train_sh = set()
    for r in train[::5]:  # sample every 5th row: 1810 rows, cheap but broad
        train_sh |= shingles(r["prompt"] + r["target"])
    shingle_hit = []
    for r in test:
        if shingles(r["prompt"] + r["target"]) & train_sh:
            shingle_hit.append(r["id"])
    checks["leakage"] = {
        "train_rows": len(train), "val_rows": len(val), "test_rows": len(test),
        "exact_prompt_target_overlap": len(exact_pt), "examples": exact_pt[:5],
        "train_prompt_equals_test_prompt": len(prompt_match), "prompt_examples": prompt_match[:5],
        "train_target_equals_a_test_target": len(target_match),
        "target_examples": target_match[:5],
        "id_overlap": len(id_match),
        "test_prompt_substring_of_train_file": len(substr_prompt),
        "test_target_substring_of_train_file": len(substr_target),
        "test_prompt_in_replay_text": len(replay_prompt),
        "test_val_exact_overlap": len(val_exact),
        "test_rows_with_20char_shingle_in_sampled_train": len(shingle_hit),
        "shingle_examples": shingle_hit[:5],
        "distinct_test_targets": len(test_t),
        "distinct_train_targets": len({r["target"] for r in train}),
        "note": ("exact rendered text (prompt+target) overlap is the leakage "
                 "criterion; target equality counts are coincidence among a tiny "
                 "closed answer set, and 20-char shingles are shared template "
                 "phrasing (e.g. same task template), not instance reuse"),
        "manifest_claims": {"text_overlap_train_test": 0},
    }

    # 3. test-data answer correctness (independent recompute) --------------
    bad_math, bad_code, bad_eval, bad_logic = [], [], [], []
    for r in test:
        m = r.get("meta") or {}
        if r["domain"] == "math":
            try:
                expr = str(m.get("expr", ""))
                task = r["task"]
                ok = str(m.get("answer")) == str(r["target"])
                if task == "math.cmp":
                    op = re.search(r"[<>=]+", expr).group(0).replace("==", "=")
                    ok = ok and bool(eval(expr, {"__builtins__": {}})) and op == r["target"]
                elif task == "math.missing":
                    left, right = expr.split("=")
                    a, b = [int(x) for x in left.split("+")]
                    ok = ok and a + b == int(right) and b == int(r["target"]) or a == int(r["target"])
                else:
                    ok = ok and str(eval(expr, {"__builtins__": {}})) == str(r["target"])
                if not ok:
                    bad_math.append(r["id"])
            except Exception:
                bad_math.append(r["id"])
        elif r["task"] == "code.complete":
            try:
                pre = m.get("prompt_src", r["prompt"])
                ast.parse(pre + r["target"])
                if m.get("func_src"):
                    ast.parse(m["func_src"])
            except Exception:
                bad_code.append(r["id"])
        elif r["task"] == "code.eval":
            try:
                ns = {}
                exec(m["func_src"], ns)
                if str(eval(m["call"], ns)) != str(r["target"]):
                    bad_eval.append(r["id"])
            except Exception:
                bad_eval.append(r["id"])
        elif r["domain"] == "logic" and m.get("answer") is not None:
            if str(m["answer"]) != str(r["target"]):
                bad_logic.append(r["id"])
    checks["test_data_validity"] = {
        "math_bad": len(bad_math), "math_examples": bad_math[:5],
        "code_complete_bad": len(bad_code), "code_examples": bad_code[:5],
        "code_eval_bad": len(bad_eval), "eval_examples": bad_eval[:5],
        "logic_meta_answer_mismatch": len(bad_logic), "logic_examples": bad_logic[:5],
    }

    # 4. checkpoint provenance --------------------------------------------
    ckpts = {}
    cand_globs = [
        "artifacts/ladder_c6_seed505/teacher_deepseek_c6_seed505_step100.pt",
        "artifacts/ladder_c6_seed505/teacher_deepseek_c6_seed505_step300.pt",
        "artifacts/ladder_c6_seed505/teacher_deepseek_c6_seed505_step600.pt",
        "artifacts/c6_seed606/teacher_deepseek_c6_seed606.pt",
        "artifacts/c6_seed707/teacher_deepseek_c6_seed707.pt",
        "artifacts/r6_seed505/teacher_deepseek_r6_seed505.pt",
        "artifacts/c4_seed505/teacher_deepseek_c4_seed505.pt",
        "artifacts/pilot_lr1e4/teacher_deepseek_pilot1e4_seed9001.pt",
        "artifacts/pilot_lr3e4/teacher_deepseek_pilot3e4_seed9001.pt",
    ]
    for rel in cand_globs:
        p = PKG / rel
        ent = {"path": str(p), "exists": p.exists()}
        if p.exists():
            ck = torch.load(p, map_location="cpu", weights_only=True)
            meta = ck.get("meta") or {}
            ent.update({
                "sha256": sha256_file(p), "format": ck.get("format"),
                "basesha256": ck.get("basesha256"),
                "base_ok": ck.get("basesha256") == BASE_SHA,
                "layers": ck.get("layers"), "context": ck.get("context"),
                "vocab_chars": len(ck.get("chars", [])), "merges": len(ck.get("merges", [])),
                "meta_keys": sorted(meta.keys()), "meta": meta,
                "embedded_data_hashes": {k: meta.get(k) for k in
                                          ("train_sha256", "val_sha256", "replay_sha256")},
            })
        ckpts[rel] = ent
    checks["checkpoints"] = ckpts

    # 5. reproducibility ---------------------------------------------------
    repro = {}
    for rel in ("artifacts/ladder_c6_seed505/teacher_deepseek_c6_seed505_step600.pt",
                "artifacts/c6_seed606/teacher_deepseek_c6_seed606.pt"):
        p = PKG / rel
        if not p.exists():
            continue
        a = torch.load(p, map_location="cpu", weights_only=True)["state"]
        b = torch.load(p, map_location="cpu", weights_only=True)["state"]
        equal = all(torch.equal(a[k], b[k]) for k in a)
        repro[rel] = {"reload_state_dict_bitwise_equal": equal}
    fps = []
    for rel in ("artifacts/ladder_c6_seed505/teacher_deepseek_c6_seed505_step600.pt",):
        p = PKG / rel
        if not p.exists():
            continue
        for _ in range(2):
            out = subprocess.run(
                [PY, str(OUT / "independent_eval.py"), "--ckpt", str(p), "--logits-check"],
                capture_output=True, text=True, timeout=300)
            fps.append(out.stdout.strip())
        repro[rel]["logits_fingerprint_across_processes"] = {
            "equal": len(set(fps)) == 1 and fps[0] != "", "values": fps}
    checks["reproducibility"] = repro

    # 6. protocol facts / deviations --------------------------------------
    facts = {"protocol_sha256": sha256_file(PKG / "PROTOCOL.md"),
             "protocol_mtime": str((PKG / "PROTOCOL.md").stat().st_mtime)}
    logs = {}
    for name in ("logs_ladder505.log", "logs_c6_606.log", "logs_c6_707.log",
                 "logs_r6_505.log", "logs_c4_505.log"):
        p = PKG / name
        txt = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
        last = [ln for ln in txt.splitlines() if ln.strip()][-3:]
        logs[name] = {"mtime": str(p.stat().st_mtime) if p.exists() else None,
                      "n_lines": len(txt.splitlines()), "tail": last,
                      "mentions_test_jsonl": "data/test.jsonl" in txt,
                      "exit_143": "EXIT:143" in txt, "exit_0": "EXIT:0" in txt}
    facts["training_logs"] = logs
    facts["lead_eval_script_budgets"] = {"source": "teacher_deepseek/src/eval_teacher.py",
                                          "max_new": "math/logic/zh/code = 8/10/10/24"}
    facts["protocol_budgets"] = "math/logic/zh/code = 10/12/12/32"
    results = {}
    for p in sorted((PKG / "results").glob("*.json")) if (PKG / "results").exists() else []:
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            results[p.name] = {"unreadable": True}
            continue
        results[p.name] = {"mtime": str(p.stat().st_mtime),
                           "checkpoint": j.get("checkpoint", {}).get("path"),
                           "checkpoint_sha256": j.get("checkpoint", {}).get("sha256"),
                           "limit_per_task": j.get("limit_per_task"),
                           "rows": j.get("test_data", {}).get("rows"),
                           "overall_exact": j.get("generation", {}).get("overall", {}).get("exact"),
                           "overall_n": j.get("generation", {}).get("overall", {}).get("n"),
                           "overall_rate": j.get("generation", {}).get("overall", {}).get("exact_rate"),
                           "by_domain_exact": {d: v.get("exact") for d, v in
                                               (j.get("generation", {}).get("by_domain", {}) or {}).items()}}
    facts["lead_results"] = results
    checks["protocol_facts"] = facts

    (OUT / "checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=1))
    print(json.dumps({"ok": True, "written": str(OUT / "checks.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
