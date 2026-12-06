"""Teacher DeepSeek: legacy regression evaluation (secondary evidence only).

Re-runs the historical evaluation material that earlier sprints used, so the
report can say whether continued training changed the old domains.  These sets
are explicitly NOT holdouts: `work/inventory/LEGACY_EVAL/CONTAMINATION.md`
documents repeated use and one historical train overlap.  Numbers from this
script are regression diagnostics, never new-evidence test scores.

Measures, matching the original protocols:
- prose LM loss / token accuracy on the historical zh/en/code sets;
- code completion answer loss + greedy AST exactness on splits.json test/novel;
- exact native answers on the Sprint 06/07 arithmetic suites;
- LM loss on the shared guard strings.

Usage:
  python eval_legacy.py --ckpt <ckpt.pt> --out results/legacy_<name>.json
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

SRC = Path(__file__).resolve().parent
PKG = SRC.parent
REPO = PKG.parent
sys.path.insert(0, str(REPO))

from model import Dense, UnicodeHybrid  # noqa: E402

PAD, BOS, EOS = 0, 1, 2


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rows_of(docs, tokenizer, context):
    out = []
    for s in docs:
        a = tokenizer.encode(s, bos=True, eos=True)
        for i in range(0, len(a) - 1, 64):
            x = torch.tensor(a[i:i + 65])
            out.append((x[:-1].tolist(), x[1:].tolist()))
    return out


def pad_batch(items):
    n = max(len(x) for x, _ in items)
    x = torch.full((len(items), n), PAD, dtype=torch.long)
    y = torch.full((len(items), n), -100, dtype=torch.long)
    for i, (a, b) in enumerate(items):
        x[i, :len(a)] = torch.tensor(a, dtype=torch.long)
        y[i, :len(b)] = torch.tensor(b, dtype=torch.long)
    return x, y


@torch.no_grad()
def lm_eval(model, items):
    loss = n = ok = 0
    for i in range(0, len(items), 16):
        x, y = pad_batch(items[i:i + 16])
        z = model(x)
        m = y != -100
        loss += float(F.cross_entropy(z[m], y[m], reduction="sum"))
        n += int(m.sum())
        ok += int((z[m].argmax(-1) == y[m]).sum())
    return {"loss": loss / max(n, 1), "token_accuracy": ok / max(n, 1), "tokens": n}


def answer_row(prompt, target, tokenizer):
    p = tokenizer.encode(prompt, bos=True)
    t = tokenizer.encode(target, eos=True)
    ids = p + t
    return ids[:-1], [-100] * (len(p) - 1) + ids[len(p):]


@torch.no_grad()
def greedy(model, tokenizer, prompt, max_new=32):
    ids = tokenizer.encode(prompt, bos=True)
    out = []
    for _ in range(max_new):
        logits = model(torch.tensor([ids], dtype=torch.long))[0, -1].clone()
        logits[:2] = -torch.inf
        nxt = int(logits.argmax())
        if nxt == EOS:
            break
        ids.append(nxt)
        out.append(nxt)
    try:
        return tokenizer.decode(out), True
    except UnicodeDecodeError:
        return tokenizer.decode(out, errors="replace"), False


def norm(s):
    return " ".join(s.strip().split())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--legacy-dir", type=Path, default=Path("/root/workspace/work/inventory/LEGACY_EVAL"))
    ap.add_argument("--sprint05-dir", type=Path, default=Path("/root/workspace/work/baseline/sprint05"))
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.monotonic()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    tokenizer = UnicodeHybrid(ckpt["chars"], ckpt["merges"])
    context = int(ckpt["context"])
    model = Dense(tokenizer.vocab, context=context, layers=int(ckpt["layers"]))
    model.load_state_dict(ckpt["state"])
    model.eval()

    legacy = json.loads((args.legacy_dir / "legacy_test_sets.json").read_text(encoding="utf-8"))
    arith = json.loads((args.legacy_dir / "arithmetic_suites.json").read_text(encoding="utf-8"))
    splits = json.loads((args.sprint05_dir / "splits.json").read_text(encoding="utf-8"))

    result = {
        "scope": "legacy regression diagnostics; these sets are NOT holdouts",
        "checkpoint": {"path": str(args.ckpt), "sha256": sha256_file(args.ckpt),
                       "format": ckpt.get("format")},
        "env": {"torch": torch.__version__, "threads": args.threads},
        "prose": {},
        "guard": {},
        "code": {},
        "arithmetic": {},
    }

    for entry in legacy["sets"]:
        if "items" not in entry:
            continue
        items = entry["items"]
        if isinstance(items, dict) and "zh" in items:
            result["prose"][entry["id"]] = {
                domain: lm_eval(model, rows_of(items[domain], tokenizer, context))
                for domain in ("zh", "en", "code")
            }

    guard = arith["sprint06_07"]["guard_strings_shared_by_06_07"]
    for domain, strings in guard.items():
        result["guard"][domain] = lm_eval(model, rows_of(strings, tokenizer, context))

    for split in ("test", "novel"):
        pairs = splits[split]
        items = [answer_row(q, a, tokenizer) for q, a in pairs]
        loss = lm_eval(model, items)
        outs = []
        for q, a in pairs:
            text, valid = greedy(model, tokenizer, q, 32)
            syntax = ast_exact = False
            try:
                ast.parse(q + text)
                syntax = True
                ast_exact = ast.dump(ast.parse(q + text)) == ast.dump(ast.parse(q + a))
            except (SyntaxError, ValueError):
                pass
            outs.append({"prompt": q, "expected": a, "output": text, "valid_utf8": valid,
                         "syntax": syntax, "exact_ast": ast_exact})
        result["code"][split] = {
            "n": len(pairs), "loss": loss["loss"],
            "syntax": sum(o["syntax"] for o in outs),
            "exact_ast": sum(o["exact_ast"] for o in outs),
            "outputs": outs,
        }

    for suite in ("sprint06", "sprint07"):
        for setName in ("test_held_numbers", "test_new_wording"):
            pairs = arith["sprint06_07"][suite][setName]
            exact = 0
            for item in pairs:
                text, _ = greedy(model, tokenizer, item["prompt"], 8)
                exact += int(norm(text) == norm(item["target"]))
            result["arithmetic"][f"{suite}.{setName}"] = {"n": len(pairs), "exact": exact,
                                                          "exact_rate": exact / max(len(pairs), 1)}

    result["wall_seconds"] = round(time.monotonic() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print("LEGACY", json.dumps({
        "ckpt": str(args.ckpt),
        "prose": {k: {d: round(v["loss"], 4) for d, v in sets.items()} for k, sets in result["prose"].items()},
        "guard": {k: round(v["loss"], 4) for k, v in result["guard"].items()},
        "code": {k: {"loss": round(v["loss"], 4), "syntax": v["syntax"], "exact_ast": v["exact_ast"]}
                 for k, v in result["code"].items()},
        "arithmetic": result["arithmetic"],
        "seconds": result["wall_seconds"],
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())