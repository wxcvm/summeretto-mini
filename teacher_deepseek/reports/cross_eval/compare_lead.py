#!/usr/bin/env python3
"""Cross-check my independent subset metrics against the Lead's results JSONs.

Reads my results/*.json (subset10 runs) plus teacher_deepseek/results/*.json and
writes /root/workspace/work/cross_eval/cross_eval.json.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path("/root/workspace/work/cross_eval")
RES = HERE / "results"
PKG = Path("/root/workspace/summeretto-mini/teacher_deepseek")
TASKS = ["math.add", "math.sub", "math.mul", "math.cmp", "math.missing",
         "math.mixed", "code.complete", "code.eval", "zh.reading", "zh.synonym",
         "zh.antonym", "zh.senttype", "logic.seq", "logic.syllogism",
         "logic.transitive", "logic.rank"]


def load_mine(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def load_lead(name):
    p = PKG / "results" / name
    return json.loads(p.read_text()) if p.exists() else None


def mine_metrics(j):
    out = {"per_task": {}, "by_domain": {}, "overall": {}, "code": {},
           "checkpoint": j["checkpoint"], "test_data": j["test_data"]}
    for t, st in j["per_task"].items():
        out["per_task"][t] = {"n": st["n"], "exact": st["exact"],
                              "exact_lead_budget": st["exact_lead_budget"],
                              "empty": st["empty"], "tokens": st["tokens"],
                              "syntax": st["syntax"], "ast_exact": st["ast_exact"],
                              "code_n": st["code_n"]}
    for d, v in j["by_domain"].items():
        out["by_domain"][d] = {k: v[k] for k in
                               ("n", "exact", "exact_rate", "syntax", "ast_exact", "code_n")}
    o = j["overall"]
    out["overall"] = {k: o[k] for k in
                      ("n", "exact", "exact_rate", "exact_rate_lead_budget",
                       "tokens", "empty", "syntax", "ast_exact", "code_n")}
    out["code"] = {"syntax": o["syntax"], "code_n": o["code_n"],
                   "ast_exact": o["ast_exact"],
                   "syntax_rate": o["syntax_rate"], "ast_exact_rate": o["ast_exact_rate"]}
    return out


def lead_metrics(j):
    g = j["generation"]
    per_task = {t: {"n": v["n"], "exact": v["exact"], "syntax": v.get("syntax"),
                    "ast_exact": v.get("ast_exact"), "code_n": v.get("code_n"),
                    "tokens": v.get("tokens"), "empty": v.get("empty")}
                for t, v in g["per_task"].items()}
    by_domain = {d: {k: v.get(k) for k in ("n", "exact", "exact_rate", "syntax",
                                            "ast_exact", "code_n")}
                 for d, v in g["by_domain"].items()}
    o = g["overall"]
    return {"per_task": per_task, "by_domain": by_domain,
            "overall": {k: o.get(k) for k in ("n", "exact", "exact_rate", "tokens",
                                              "empty", "syntax", "ast_exact", "code_n")},
            "checkpoint_sha256": j["checkpoint"]["sha256"],
            "limits": {"limit_per_task": j.get("limit_per_task")}}


def pair(mine, lead):
    a, b = mine_metrics(mine), lead_metrics(lead)
    per = {}
    for t in TASKS:
        ma = a["per_task"].get(t, {}).get("exact")
        mb = b["per_task"].get(t, {}).get("exact")
        per[t] = {"mine": ma, "lead": mb,
                  "diff": (None if ma is None or mb is None else ma - mb)}
    diffs = [abs(v["diff"]) for v in per.values() if v["diff"] is not None]
    return {
        "mine_overall": a["overall"], "lead_overall": b["overall"],
        "mine_by_domain": a["by_domain"], "lead_by_domain": b["by_domain"],
        "per_task": per,
        "max_abs_diff_per_task": max(diffs) if diffs else None,
        "tasks_with_diff_gt2": [t for t, v in per.items()
                                if v["diff"] is not None and abs(v["diff"]) > 2],
        "same_checkpoint_sha": a["checkpoint"]["sha256"] == b["checkpoint_sha256"],
        "mine_code": a["code"],
        "lead_code": {"syntax": b["overall"]["syntax"],
                      "code_n": b["overall"]["code_n"],
                      "ast_exact": b["overall"]["ast_exact"]},
        "mine_test_data": a["test_data"], "lead_limits": b["limits"],
    }


def compute_acceptance(rows, base_row, c6_row, extra_lead_seed):
    out = {"protocol_rules": {}}
    mo_b = base_row["mine_overall"]
    mo_c = c6_row["mine_overall"]
    out["protocol_rules"]["1_mean_c6_overall_rate_gt_base"] = {
        "base": mo_b["exact_rate"], "c6": mo_c["exact_rate"],
        "pass": mo_c["exact_rate"] > mo_b["exact_rate"]}
    seeds = [{"arm": "c6_505_step600", "overall_exact": mo_c["exact"], "n": mo_c["n"],
              "source": "independent cross-eval"}]
    if extra_lead_seed:
        o = extra_lead_seed["overall"]
        seeds.append({"arm": "c6_606", "overall_exact": o["exact"], "n": o["n"],
                      "source": "Lead JSON (read-only reference, not re-run)"})
    out["protocol_rules"]["2_at_least_2_of_3_seeds_ge_base"] = {
        "base_exact": mo_b["exact"], "seeds": seeds,
        "evaluated_seeds": len(seeds),
        "pass": len(seeds) >= 2 and all(s["overall_exact"] >= mo_b["exact"] for s in seeds)}
    drops = {}
    for d in ("math", "code", "zh", "logic"):
        b = base_row["mine_by_domain"][d]["exact_rate"]
        c = c6_row["mine_by_domain"][d]["exact_rate"]
        drops[d] = {"base": b, "c6": c, "drop_pp": (b - c) * 100,
                    "pass": (b - c) * 100 <= 2.0}
    out["protocol_rules"]["3_no_domain_drop_gt_2pp"] = {
        "domains": drops, "pass": all(v["pass"] for v in drops.values())}
    out["status"] = "passed_subset" if all(
        r.get("pass") for r in out["protocol_rules"].values()) else "failed_subset"
    return out


def main() -> int:
    mine_base = load_mine("base_sprint05_subset10.json")
    mine_c6 = load_mine("c6_505_step600_subset10.json")
    mine_606 = load_mine("c6_606_subset10.json")
    lead_base = load_lead("baseline_sprint05_test_subset.json")
    lead_c6 = load_lead("eval_c6_505_step600_test_subset.json")
    lead_606 = load_lead("eval_c6_606_test_subset.json")

    result = {"scope": "independent cross-evaluation of teacher/deepseek handoff",
              "evaluator": "cross-evaluator, independent implementation",
              "protocol": "teacher_deepseek/PROTOCOL.md (incl. section 9 amendments)"}
    cmp_rows = {}
    if mine_base and lead_base:
        cmp_rows["base_sprint05"] = pair(mine_base, lead_base)
    if mine_c6 and lead_c6:
        cmp_rows["c6_505_step600"] = pair(mine_c6, lead_c6)
    if mine_606 and lead_606:
        cmp_rows["c6_606"] = pair(mine_606, lead_606)
    result["lead_comparison"] = cmp_rows
    result["lead_606_reference"] = (lead_metrics(lead_606) if lead_606 else None)
    if mine_base and mine_c6:
        result["acceptance"] = compute_acceptance(cmp_rows, cmp_rows["base_sprint05"],
                                                  cmp_rows["c6_505_step600"],
                                                  result["lead_606_reference"])
    else:
        result["acceptance"] = {"status": "incomplete"}
    (HERE / "cross_eval.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(json.dumps({"written": str(HERE / "cross_eval.json"),
                      "have": list(cmp_rows.keys()),
                      "base_max_diff": cmp_rows.get("base_sprint05", {}).get("max_abs_diff_per_task"),
                      "c6_max_diff": cmp_rows.get("c6_505_step600", {}).get("max_abs_diff_per_task"),
                      "acceptance": result["acceptance"].get("status")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())