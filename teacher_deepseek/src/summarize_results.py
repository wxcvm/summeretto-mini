"""Collect Teacher DeepSeek result JSONs into a compact summary (markdown + json).

Usage: python src/summarize_results.py
Reads teacher_deepseek/results/*.json and artifacts/*/train_*.json, writes
results/summary.json and results/summary.md.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

PKG = Path(__file__).resolve().parent.parent
RESULTS = PKG / "results"
ARTIFACTS = PKG / "artifacts"


def load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def main() -> int:
    summary = {"training": [], "evaluation": [], "generated_by": "src/summarize_results.py"}
    for path in sorted(glob.glob(str(ARTIFACTS / "*" / "train_*.json"))):
        r = load(path)
        if not r:
            continue
        summary["training"].append({
            "record": str(Path(path).relative_to(PKG)),
            "seed": r.get("seed"), "steps": r.get("steps"), "tag": r.get("command", [None])[0],
            "base_sha256": r.get("base", {}).get("sha256"),
            "checkpoint_sha256": r.get("checkpoint", {}).get("sha256"),
            "before_val_loss": r.get("before_val", {}).get("loss"),
            "after_val_loss": r.get("after_val", {}).get("loss"),
            "after_val_acc": r.get("after_val", {}).get("token_accuracy"),
            "targets": r.get("targets"),
            "wall_seconds": r.get("wall_seconds"),
            "peak_rss_mib": r.get("peak_rss_mib"),
            "reload_exact": r.get("reload_exact"),
            "history": [(h["step"], round(h["val"]["loss"], 4)) for h in r.get("history", [])],
        })

    for path in sorted(glob.glob(str(RESULTS / "eval_*.json"))):
        r = load(path)
        if not r:
            continue
        summary["evaluation"].append({
            "record": str(Path(path).relative_to(PKG)),
            "checkpoint": r.get("checkpoint", {}).get("path"),
            "checkpoint_sha256": r.get("checkpoint", {}).get("sha256"),
            "rows": r.get("test_data", {}).get("rows"),
            "data_sha256": r.get("test_data", {}).get("sha256"),
            "overall": r.get("generation", {}).get("overall"),
            "by_domain": {d: {k: v for k, v in s.items() if k in
                              ("n", "exact", "exact_rate", "syntax", "ast_exact", "code_n",
                               "syntax_rate", "ast_exact_rate")}
                          for d, s in r.get("generation", {}).get("by_domain", {}).items()},
            "per_task_exact": {k: v["exact"] for k, v in r.get("generation", {}).get("per_task", {}).items()},
            "generation_seconds": r.get("generation_seconds"),
        })
    for path in sorted(glob.glob(str(RESULTS / "val_*.json"))):
        r = load(path)
        if not r:
            continue
        summary.setdefault("validation", []).append({
            "record": str(Path(path).relative_to(PKG)),
            "checkpoint": r.get("checkpoint", {}).get("path"),
            "rows": r.get("test_data", {}).get("rows"),
            "overall": r.get("generation", {}).get("overall"),
            "by_domain": {d: s.get("exact_rate") for d, s in r.get("generation", {}).get("by_domain", {}).items()},
        })

    (RESULTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Teacher DeepSeek result summary", "", "## Training runs", "",
             "| record | seed | steps | base sha | ckpt sha | val loss before -> after | targets | reload |",
             "|---|---:|---:|---|---|---:|---:|---|"]
    for t in summary["training"]:
        lines.append("| {record} | {seed} | {steps} | `{b}` | `{c}` | {a:.4f} -> {z:.4f} | {t} | {r} |".format(
            record=t["record"], seed=t["seed"], steps=t["steps"],
            b=(t["base_sha256"] or "")[:12], c=(t["checkpoint_sha256"] or "")[:12],
            a=t["before_val_loss"] or 0, z=t["after_val_loss"] or 0,
            t=t["targets"], r=t["reload_exact"]))
    lines += ["", "## Frozen-test evaluations", "",
              "| record | rows | exact overall | math | code | zh | logic | code AST exact |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for e in summary["evaluation"]:
        o = e["overall"] or {}
        d = e["by_domain"] or {}
        lines.append("| {rec} | {n} | {ex}/{tot} | {m} | {c} | {z} | {l} | {ast} |".format(
            rec=e["record"], n=e["rows"], ex=o.get("exact", 0), tot=o.get("n", 0),
            m=d.get("math", {}).get("exact"), c=d.get("code", {}).get("exact"),
            z=d.get("zh", {}).get("exact"), l=d.get("logic", {}).get("exact"),
            ast=o.get("ast_exact")))
    lines += ["", "## Notes", "",
              "- Comparison basis: stratified subset, first 10 rows per task (160 rows). Full frozen test has 1,380 rows and is committed.",
              "- Not completed (device power/thermal limit): third seed 707, replay-only control R6, 4-layer capacity control C4.",
              "- The base checkpoint (a95d3de2) never emits EOS, so 80/160 of its outputs are empty.",
              "- Learning-rate pilot (validation only): lr 1e-4 val loss 2.3294 vs lr 3e-4 1.6882 -> lr 3e-4 used.",
              "- Checkpoint SHA-256 and run provenance: results/train_records/, results/c6_505_step600_provenance.json.",
              "- Independent cross-evaluation: work/cross_eval/CROSS_EVAL.md (metric-level accept, handoff needs-work for missing controls).",
              "",
              "## Limitations and acceptance (PROTOCOL section 7)",
              "",
              "- 1,235,456-parameter experimental model on narrow synthetic suites; not general reasoning, not 7B, not 256K, no community comparison.",
              "- Single machine, CPU, 2 threads; completed seed spread 36 vs 31 exact / 160 (22.5% vs 19.4%).",
              "- Metric-level acceptance rule passes on the stratified subset (22.5%>0; both seeds >= base; no domain drop),",
              "  but the attribution question (new curriculum vs simply more updates) is NOT proven because R6/C4 were aborted.",
              "- Candidate is handed over for cross-evaluation only; not promoted to v5.0."]
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())