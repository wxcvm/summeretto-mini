"""Research candidate gate. Passing does NOT authorize v5.0 release."""
import argparse
import json
import math
from pathlib import Path

def evaluate(report, tolerance=0.05):
    if not 0 <= tolerance <= 0.05:
        raise ValueError("tolerance must be between 0 and 0.05")
    checks = {}
    try:
        checks["reload"] = report["reload"] is True
        before, after = report["before"], report["after"]
        for key in ("held_numbers", "new_wording"):
            a, b = before[key], after[key]
            n = a["generated_count"]
            checks[key+"_coverage"] = (type(n) is int and n > 0 and n == b["generated_count"]
                and len(a["outputs"]) == len(b["outputs"]) == n
                and [(x["prompt"], x["expected"]) for x in a["outputs"]] ==
                    [(x["prompt"], x["expected"]) for x in b["outputs"]]
                and len({x["prompt"] for x in a["outputs"]}) == n
                and all(type(x["exact"]) is bool and x["exact"] == (x["output"].strip() == x["expected"].strip())
                        for x in a["outputs"] + b["outputs"])
                and a["exact"] == sum(x["exact"] for x in a["outputs"])
                and b["exact"] == sum(x["exact"] for x in b["outputs"]))
            checks[key+"_accuracy"] = 0 <= a["exact"] <= b["exact"] <= n and b["exact"] > 0
        checks["actual_improvement"] = sum(after[k]["exact"] for k in ("held_numbers","new_wording")) > sum(before[k]["exact"] for k in ("held_numbers","new_wording"))
        for key in ("zh", "en", "code"):
            a, b = before["guard"][key], after["guard"][key]
            x, y = a["loss"], b["loss"]
            checks[key+"_nonregression"] = (a["tokens"] == b["tokens"] and a["tokens"] > 0
                and math.isfinite(x) and math.isfinite(y) and x > 0 and 0 <= y <= x*(1+tolerance))
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        checks["valid_schema"] = False
    return {"candidate_promotable": bool(checks) and all(checks.values()), "checks": checks,
            "scope": "single-run arithmetic and language guard; not a release certification"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    args=p.parse_args()
    r=evaluate(json.loads(args.report.read_text(encoding="utf-8")))
    print(json.dumps(r,indent=2))
    return 0 if r["candidate_promotable"] else 1

if __name__=="__main__":
    raise SystemExit(main())
