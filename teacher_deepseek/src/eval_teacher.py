"""Teacher DeepSeek: frozen-test evaluation for Summeretto Mini checkpoints.

Loads a checkpoint (Sprint 05 base or a Teacher DeepSeek continuation), runs
deterministic greedy generation over the frozen test split, and reports
native-answer exact match plus teacher-forced loss per domain and task.

The test split is read only, never trained on and never used for checkpoint
selection.  Code answers are additionally checked with the Python AST, so a
model cannot score by emitting arbitrary text that merely contains the answer.

Usage:
  python eval_teacher.py --ckpt <checkpoint.pt> --data teacher_deepseek/data/test.jsonl \
      --out teacher_deepseek/results/eval_<name>.json
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import platform
import resource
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

# Greedy budgets per domain (kept small so a wrong answer is not rescued by
# spending more tokens than the reference answer needs).  Reference answers are
# 1-6 tokens outside code, so these budgets are generous but bounded.
MAX_NEW = {"math": 8, "logic": 10, "zh": 10, "code": 24}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_answer(text: str) -> str:
    return " ".join(text.strip().split())


def encode_masked(row: dict, tokenizer: UnicodeHybrid):
    p = tokenizer.encode(row["prompt"], bos=True)
    t = tokenizer.encode(row["target"], eos=True)
    ids = p + t
    return ids[:-1], [-100] * (len(p) - 1) + ids[len(p):], ids


def pad_batch(items):
    n = max(len(x) for x, _ in items)
    x = torch.full((len(items), n), PAD, dtype=torch.long)
    y = torch.full((len(items), n), -100, dtype=torch.long)
    for i, (a, b) in enumerate(items):
        x[i, :len(a)] = torch.tensor(a, dtype=torch.long)
        y[i, :len(b)] = torch.tensor(b, dtype=torch.long)
    return x, y


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new):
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
        text = tokenizer.decode(out)
        valid = True
    except UnicodeDecodeError:
        text = tokenizer.decode(out, errors="replace")
        valid = False
    return text, len(out), valid


@torch.no_grad()
def generate_batch(model, tokenizer, prompts: list[str], max_new: int) -> list[tuple[str, int, bool]]:
    """Right-padded batched greedy decoding.

    Causal masking means right padding cannot influence any earlier position, so
    we gather the logits at each row's own last real position.  This is the same
    deterministic greedy rule as `generate`, only batched for evaluation speed.
    """
    B = len(prompts)
    seqs = [tokenizer.encode(p, bos=True) for p in prompts]
    out_tokens: list[list[int]] = [[] for _ in range(B)]
    done = [False] * B
    for _ in range(max_new):
        L = max(len(s) for s in seqs)
        x = torch.full((B, L), PAD, dtype=torch.long)
        for i, s in enumerate(seqs):
            if s:
                x[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        logits = model(x)
        idx = torch.tensor([max(len(s) - 1, 0) for s in seqs])
        nxt_logits = logits[torch.arange(B), idx, :].clone()
        nxt_logits[:, :2] = -torch.inf
        nxt = nxt_logits.argmax(-1).tolist()
        for i in range(B):
            if done[i]:
                continue
            v = int(nxt[i])
            if v == EOS:
                done[i] = True
                continue
            seqs[i].append(v)
            out_tokens[i].append(v)
        if all(done):
            break
    results = []
    for toks in out_tokens:
        try:
            text = tokenizer.decode(toks)
            valid = True
        except UnicodeDecodeError:
            text = tokenizer.decode(toks, errors="replace")
            valid = False
        results.append((text, len(toks), valid))
    return results


def code_checks(row: dict, output: str) -> dict:
    """Return syntax_valid / ast_exact for code.complete rows."""
    task = row.get("task", "")
    if task != "code.complete":
        return {"syntax": None, "ast_exact": None}
    meta = row.get("meta") or {}
    prompt_src = meta.get("prompt_src", row["prompt"])
    target_src = meta.get("func_src", prompt_src + row["target"])
    generated_src = prompt_src + output
    try:
        got = ast.parse(generated_src)
        syntax = True
    except (SyntaxError, ValueError):
        got = None
        syntax = False
    ast_exact = None
    if syntax:
        try:
            ref = ast.parse(target_src)
            ast_exact = ast.dump(got) == ast.dump(ref)
        except (SyntaxError, ValueError):
            ast_exact = False
    return {"syntax": syntax, "ast_exact": ast_exact}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=PKG / "data" / "test.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit-per-domain", type=int, default=0,
                    help="evaluate only the first N rows per domain (0 = all)")
    ap.add_argument("--limit-per-task", type=int, default=0,
                    help="evaluate only the first N rows per task (0 = all)")
    ap.add_argument("--sample-n", type=int, default=0,
                    help="randomly sample N rows from the data file (0 = all)")
    ap.add_argument("--sample-seed", type=int, default=1234)
    ap.add_argument("--samples-per-task", type=int, default=5)
    ap.add_argument("--gen-batch-size", type=int, default=24)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    t0 = time.monotonic()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    tokenizer = UnicodeHybrid(ckpt["chars"], ckpt["merges"])
    context = int(ckpt["context"])
    layers = int(ckpt["layers"])
    model = Dense(tokenizer.vocab, context=context, layers=layers)
    model.load_state_dict(ckpt["state"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    rows = load_jsonl(args.data)
    if args.sample_n > 0 and args.sample_n < len(rows):
        import random as _random
        rows = _random.Random(args.sample_seed).sample(rows, args.sample_n)
    by_domain: dict[str, list[dict]] = {}
    for r in rows:
        by_domain.setdefault(r["domain"], []).append(r)
    if args.limit_per_task > 0:
        per_task_limit: dict[str, int] = {}
        kept = []
        for r in rows:
            n = per_task_limit.get(r["task"], 0)
            if n < args.limit_per_task:
                per_task_limit[r["task"]] = n + 1
                kept.append(r)
        rows = kept
        by_domain = {}
        for r in rows:
            by_domain.setdefault(r["domain"], []).append(r)
    if args.limit_per_domain > 0:
        by_domain = {k: v[:args.limit_per_domain] for k, v in by_domain.items()}
        rows = [r for v in by_domain.values() for r in v]

    # ---- teacher-forced loss per task ------------------------------------- #
    tf_by_task: dict[str, dict] = {}
    tf_items: dict[str, list] = {}
    for r in rows:
        tf_items.setdefault(r["task"], []).append(encode_masked(r, tokenizer)[:2])
    for task, items in tf_items.items():
        loss_sum = 0.0
        tok = 0
        correct = 0
        for i in range(0, len(items), 32):
            x, y = pad_batch(items[i:i + 32])
            with torch.no_grad():
                logits = model(x)
            m = y != -100
            loss_sum += float(F.cross_entropy(logits[m], y[m], reduction="sum"))
            tok += int(m.sum())
            correct += int((logits[m].argmax(-1) == y[m]).sum())
        tf_by_task[task] = {"loss": loss_sum / max(tok, 1),
                            "token_accuracy": correct / max(tok, 1),
                            "tokens": tok, "n": len(items)}

    # ---- native greedy generation (batched, deterministic) ----------------- #
    per_task: dict[str, dict] = {}
    samples: dict[str, list] = {}
    by_domain_rows: dict[str, list[dict]] = {}
    for r in rows:
        by_domain_rows.setdefault(r["domain"], []).append(r)
    gen_t0 = time.monotonic()
    for domain, drows in by_domain_rows.items():
        max_new = MAX_NEW.get(domain, 32)
        # group by prompt length to minimise padding cost, keep deterministic order
        order = sorted(range(len(drows)), key=lambda i: (len(drows[i]["prompt"]), i))
        outputs: list[tuple[str, int, bool] | None] = [None] * len(drows)
        for start in range(0, len(order), args.gen_batch_size):
            idxs = order[start:start + args.gen_batch_size]
            gens = generate_batch(model, tokenizer, [drows[i]["prompt"] for i in idxs], max_new)
            for i, g in zip(idxs, gens):
                outputs[i] = g
        for r, (out, ntok, valid) in zip(drows, outputs):
            task = r["task"]
            st = per_task.setdefault(task, {
                "domain": r["domain"], "n": 0, "exact": 0, "tokens": 0,
                "empty": 0, "valid_utf8": 0, "syntax": 0, "ast_exact": 0,
                "code_n": 0, "elapsed_s": 0.0})
            exact = normalize_answer(out) == normalize_answer(r["target"])
            st["n"] += 1
            st["exact"] += int(exact)
            st["tokens"] += ntok
            st["empty"] += int(len(out.strip()) == 0)
            st["valid_utf8"] += int(valid)
            cc = code_checks(r, out)
            if cc["syntax"] is not None:
                st["code_n"] += 1
                st["syntax"] += int(bool(cc["syntax"]))
                st["ast_exact"] += int(bool(cc["ast_exact"]))
            if len(samples.setdefault(task, [])) < args.samples_per_task:
                samples[task].append({
                    "id": r["id"], "prompt": r["prompt"], "target": r["target"],
                    "output": out, "exact": exact, "valid_utf8": valid,
                    "syntax": cc["syntax"], "ast_exact": cc["ast_exact"],
                })
    gen_elapsed = time.monotonic() - gen_t0

    def summarize(task_stats: dict[str, dict]) -> dict:
        agg = {"n": 0, "exact": 0, "tokens": 0, "empty": 0, "valid_utf8": 0,
               "syntax": 0, "ast_exact": 0, "code_n": 0}
        for st in task_stats.values():
            for k in agg:
                agg[k] += st[k]
        agg["exact_rate"] = agg["exact"] / max(agg["n"], 1)
        agg["syntax_rate"] = agg["syntax"] / max(agg["code_n"], 1) if agg["code_n"] else None
        agg["ast_exact_rate"] = agg["ast_exact"] / max(agg["code_n"], 1) if agg["code_n"] else None
        return agg

    per_domain_tasks: dict[str, dict[str, dict]] = {}
    for task, st in per_task.items():
        per_domain_tasks.setdefault(st["domain"], {})[task] = st

    result = {
        "scope": "Teacher DeepSeek frozen-test evaluation; deterministic greedy; not a release",
        "checkpoint": {"path": str(args.ckpt), "sha256": sha256_file(args.ckpt),
                       "format": ckpt.get("format"), "params": n_params,
                       "context": context, "layers": layers, "vocab": tokenizer.vocab},
        "test_data": {"path": str(args.data), "sha256": sha256_file(args.data),
                      "rows": len(rows)},
        "limit_per_domain": args.limit_per_domain,
        "limit_per_task": args.limit_per_task,
        "sample_n": args.sample_n,
        "sample_seed": args.sample_seed,
        "teacher_forced": tf_by_task,
        "generation": {"per_task": per_task,
                       "by_domain": {d: summarize(t) for d, t in per_domain_tasks.items()},
                       "overall": summarize(per_task)},
        "samples": samples,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "machine": platform.machine(), "threads": args.threads},
        "generation_seconds": round(gen_elapsed, 2),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print("EVAL", json.dumps({"ckpt": str(args.ckpt), "overall": result["generation"]["overall"],
                               "per_task_exact": {k: v["exact"] for k, v in per_task.items()},
                               "seconds": result["wall_seconds"]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())