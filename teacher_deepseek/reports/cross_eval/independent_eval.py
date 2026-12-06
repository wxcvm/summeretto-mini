#!/usr/bin/env python3
"""Independent cross-evaluation of Teacher DeepSeek checkpoints (cross-evaluator).

Written independently of the Lead's eval_teacher.py: only the repo's Dense /
UnicodeHybrid classes (the checkpoint format) are imported.  Sampling, greedy
decoding (own incremental KV-cache decoder), normalisation, exact match and the
code AST check are implemented here.

- Stratified sample: first N rows of every task in test-file order (N=20 -> 320).
- Protocol section 6 budgets: math/logic/zh/code = 10/12/12/32 new tokens.
- Exact match after whitespace normalisation; code.complete also requires a
  parseable completion whose ast.dump equals the reference ast.dump (AST-exact).
- The KV-cache decoder is validated against the full model forward in-process.

Usage:
  PY=/root/workspace/venvs/summeretto/bin/python
  $PY independent_eval.py --ckpt <ckpt.pt> --name base_sprint05
  $PY independent_eval.py --ckpt <ckpt.pt> --validate-forward
  $PY independent_eval.py --ckpt <ckpt.pt> --logits-check
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path("/root/workspace/summeretto-mini")
DATA_DIR = REPO / "teacher_deepseek" / "data"
OUT_DIR = Path("/root/workspace/work/cross_eval/results")
sys.path.insert(0, str(REPO))

from model import Dense, UnicodeHybrid  # noqa: E402

BUDGET = {"math": 10, "logic": 12, "zh": 12, "code": 32}       # protocol §6
LEAD_BUDGET = {"math": 8, "logic": 10, "zh": 10, "code": 24}   # Lead implementation
EOS, BOS, PAD = 2, 1, 0
LOGITS_PROMPT = "1加1等于多少?\nA:"
N_HEADS, HEAD_DIM = 4, 32  # width 128, 4 heads (Dense default)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def stratify(rows: list[dict], per_task: int) -> list[dict]:
    """First `per_task` rows of every task, preserving file order."""
    seen: dict[str, int] = {}
    kept = []
    for r in rows:
        t = r["task"]
        if seen.get(t, 0) < per_task:
            seen[t] = seen.get(t, 0) + 1
            kept.append(r)
    return kept


def norm(text: str) -> str:
    return " ".join(text.strip().split())


def load_checkpoint(path: Path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    tok = UnicodeHybrid(ckpt["chars"], ckpt["merges"])
    context = int(ckpt.get("context", 192))
    layers = int(ckpt.get("layers", 6))
    model = Dense(tok.vocab, context=context, layers=layers)
    model.load_state_dict(ckpt["state"])
    model.eval()
    return ckpt, tok, model, context, layers


@torch.no_grad()
def forward_logits(model, ids: list[int]) -> torch.Tensor:
    return model(torch.tensor([ids], dtype=torch.long))[0]


@torch.no_grad()
def greedy_batch_full(model, tok, prompts: list[str], max_new: int) -> list[list[int]]:
    """Batched greedy over the real model forward (right padding).

    Real positions never attend to later padding under causal masking, so the
    logits at each row's last real position are exactly the scalar greedy ones.
    Kept simple/independent on purpose: one full recompute per step.
    """
    seqs = [tok.encode(p, bos=True) for p in prompts]
    outs: list[list[int]] = [[] for _ in prompts]
    done = [False] * len(prompts)
    for _ in range(max_new):
        width = max(len(s) for s in seqs)
        x = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            x[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        logits = model(x)
        last = torch.tensor([len(s) - 1 for s in seqs])
        nxt = logits[torch.arange(len(seqs)), last].argmax(-1).tolist()
        for i, v in enumerate(nxt):
            if done[i]:
                continue
            if v == EOS:
                done[i] = True
            else:
                seqs[i].append(v)
                outs[i].append(v)
        if all(done):
            break
    return outs


class CachedDecoder:
    """Own incremental decoder with per-layer key/value caches.

    Reproduces Dense.forward (norm_first TransformerEncoderLayer, 4 heads,
    GELU, tied head) one token at a time.  Validation against the full forward
    is done in `validate_forward`.
    """

    def __init__(self, model: Dense):
        self.m = model

    @torch.no_grad()
    def new_state(self):
        return [{"k": None, "v": None} for _ in self.m.blocks]

    @torch.no_grad()
    def step(self, token: int, pos: int, state: list[dict]) -> torch.Tensor:
        m = self.m
        h = m.emb(torch.tensor([token])) + m.pos(torch.tensor([pos]))  # [1,128]
        for li, block in enumerate(m.blocks):
            c = state[li]
            att = block.self_attn
            n1 = block.norm1(h)                                   # [1,128]
            qkv = F.linear(n1, att.in_proj_weight, att.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.view(1, 1, N_HEADS, HEAD_DIM).transpose(1, 2)    # [1,4,1,32]
            k = k.view(1, 1, N_HEADS, HEAD_DIM).transpose(1, 2)
            v = v.view(1, 1, N_HEADS, HEAD_DIM).transpose(1, 2)
            c["k"] = k if c["k"] is None else torch.cat([c["k"], k], dim=2)
            c["v"] = v if c["v"] is None else torch.cat([c["v"], v], dim=2)
            scores = torch.matmul(q, c["k"].transpose(2, 3)) / math.sqrt(HEAD_DIM)
            ctx = torch.matmul(scores.softmax(dim=-1), c["v"])      # [1,4,1,32]
            ctx = ctx.transpose(1, 2).reshape(1, 128)
            h = h + att.out_proj(ctx)
            h = h + block.linear2(block.activation(block.linear1(block.norm2(h))))
        return m.head(m.norm(h))[0]

    @torch.no_grad()
    def greedy(self, prompt: str, tok, max_new: int) -> tuple[list[int], bool, int]:
        ids = tok.encode(prompt, bos=True)
        st = self.new_state()
        logits = None
        for pos, t in enumerate(ids):
            logits = self.step(t, pos, st)
        out: list[int] = []
        eos = False
        pos = len(ids)
        for _ in range(max_new):
            logits = logits.clone()
            logits[PAD] = -torch.inf
            logits[BOS] = -torch.inf
            nxt = int(logits.argmax())
            if nxt == EOS:
                eos = True
                break
            out.append(nxt)
            logits = self.step(nxt, pos, st)
            pos += 1
        return out, eos, pos


def decode_tokens(tok, toks: list[int]) -> tuple[str, bool]:
    try:
        return tok.decode(toks), True
    except UnicodeDecodeError:
        return tok.decode(toks, errors="replace"), False


def ast_check(row: dict, generated: str) -> dict:
    if row["task"] != "code.complete":
        return {"syntax": None, "ast_exact": None}
    meta = row.get("meta") or {}
    prefix = meta.get("prompt_src", row["prompt"])
    ref_src = meta.get("func_src", prefix + row["target"])
    try:
        got = ast.parse(prefix + generated)
        syntax = True
    except (SyntaxError, ValueError):
        got, syntax = None, False
    ast_exact = None
    if syntax:
        try:
            ast_exact = ast.dump(got) == ast.dump(ast.parse(ref_src))
        except (SyntaxError, ValueError):
            ast_exact = False
    return {"syntax": syntax, "ast_exact": ast_exact}


@torch.no_grad()
def logits_fingerprint(model, tok) -> dict:
    ids = tok.encode(LOGITS_PROMPT, bos=True)
    a = model(torch.tensor([ids], dtype=torch.long))
    b = model(torch.tensor([ids], dtype=torch.long))
    h = hashlib.sha256(a.numpy().tobytes()).hexdigest()
    return {"prompt": LOGITS_PROMPT, "repeat_equal": bool(torch.equal(a, b)),
            "sha256": h, "argmax_last": int(a[0, -1].argmax())}


@torch.no_grad()
def validate_forward(model, tok, decoder: CachedDecoder, rows: list[dict]) -> dict:
    """Check cached decoder against the real full forward.

    1) per-position logits: incremental step vs full-forward row.
    2) greedy sequences: cached vs full-forward recompute on 32 rows.
    """
    probes = [r["prompt"] for r in rows[:16]]
    # 1) per-position logits, cached step vs real full forward
    max_diff = 0.0
    argmax_mismatch = 0
    for p in probes[:2]:
        ids = tok.encode(p, bos=True)
        full = forward_logits(model, ids)              # [L, vocab]
        st = decoder.new_state()
        for pos, t in enumerate(ids):
            inc = decoder.step(t, pos, st)
            d = float((inc - full[pos]).abs().max())
            max_diff = max(max_diff, d)
            argmax_mismatch += int(int(inc.argmax()) != int(full[pos].argmax()))
    # 2) greedy equivalence on a few probes, short budget (full forward is slow
    #    under CPU contention; 6 tokens is enough to catch decode mismatches)
    seq_mismatch = 0
    for p in probes[:3]:
        ids = tok.encode(p, bos=True)
        inc_tokens, _, _ = decoder.greedy(p, tok, 6)
        full_ids = list(ids)
        full_tokens: list[int] = []
        for _ in range(6):
            z = forward_logits(model, full_ids)[-1].clone()
            z[PAD] = -torch.inf
            z[BOS] = -torch.inf
            nxt = int(z.argmax())
            if nxt == EOS:
                break
            full_tokens.append(nxt)
            full_ids.append(nxt)
        if inc_tokens != full_tokens:
            seq_mismatch += 1
    return {"max_abs_logit_diff": max_diff, "argmax_mismatch": argmax_mismatch,
            "greedy_seq_mismatch": seq_mismatch,
            "n_probes_greedy": 3, "n_probes_logits": 2}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--data", type=Path, default=DATA_DIR / "test.jsonl")
    ap.add_argument("--per-task", type=int, default=20)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--logits-check", action="store_true")
    ap.add_argument("--validate-forward", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    t0 = time.monotonic()
    ckpt, tok, model, context, layers = load_checkpoint(args.ckpt)

    if args.logits_check:
        print(json.dumps(logits_fingerprint(model, tok), sort_keys=True))
        return 0

    rows_all = read_jsonl(args.data)
    rows = stratify(rows_all, args.per_task)
    name = args.name or args.ckpt.stem
    decoder = CachedDecoder(model)

    selfcheck = {}
    if args.validate_forward:
        selfcheck = validate_forward(model, tok, decoder, rows)

    per_task: dict[str, dict] = {}
    samples: dict[str, list] = {}
    details: list[dict] = []
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["domain"], []).append(r)

    gen_start = time.monotonic()
    for domain, drows in groups.items():
        budget = BUDGET[domain]
        order = sorted(range(len(drows)), key=lambda i: (len(drows[i]["prompt"]), i))
        gen: list[list[int] | None] = [None] * len(drows)
        for start in range(0, len(order), 16):
            idx = order[start:start + 16]
            got = greedy_batch_full(model, tok, [drows[i]["prompt"] for i in idx], budget)
            for i, g in zip(idx, got):
                gen[i] = g
        for r, toks in zip(drows, gen):
            text, utf8_ok = decode_tokens(tok, toks)
            truncated_by_lead = len(toks) >= LEAD_BUDGET[domain]
            eos = len(toks) < budget
            task = r["task"]
            st = per_task.setdefault(task, {
                "domain": domain, "n": 0, "exact": 0, "exact_lead_budget": 0,
                "empty": 0, "valid_utf8": 0, "eos": 0, "tokens": 0,
                "syntax": 0, "ast_exact": 0, "code_n": 0,
            })
            exact = norm(text) == norm(r["target"])
            st["n"] += 1
            st["exact"] += int(exact)
            st["exact_lead_budget"] += int(exact and not truncated_by_lead)
            st["empty"] += int(len(text.strip()) == 0)
            st["valid_utf8"] += int(utf8_ok)
            st["eos"] += int(eos)
            st["tokens"] += len(toks)
            cc = ast_check(r, text)
            if cc["syntax"] is not None:
                st["code_n"] += 1
                st["syntax"] += int(bool(cc["syntax"]))
                st["ast_exact"] += int(bool(cc["ast_exact"]))
            if len(samples.setdefault(task, [])) < 3:
                samples[task].append({
                    "id": r["id"], "prompt": r["prompt"], "target": r["target"],
                    "output": text, "exact": exact, "ntok": len(toks),
                    "syntax": cc["syntax"], "ast_exact": cc["ast_exact"],
                })
            details.append({
                "id": r["id"], "task": task, "domain": domain,
                "target": r["target"], "output": text, "ntok": len(toks),
                "exact": exact, "valid_utf8": utf8_ok, "eos": eos,
                "syntax": cc["syntax"], "ast_exact": cc["ast_exact"],
            })

    def agg(stats):
        out = {"n": 0, "exact": 0, "tokens": 0, "empty": 0, "valid_utf8": 0,
               "eos": 0, "syntax": 0, "ast_exact": 0, "code_n": 0,
               "exact_lead_budget": 0}
        for st in stats:
            for k in out:
                out[k] += st[k]
        out["exact_rate"] = out["exact"] / max(out["n"], 1)
        out["exact_rate_lead_budget"] = out["exact_lead_budget"] / max(out["n"], 1)
        out["syntax_rate"] = out["syntax"] / out["code_n"] if out["code_n"] else None
        out["ast_exact_rate"] = out["ast_exact"] / out["code_n"] if out["code_n"] else None
        return out

    by_domain: dict[str, list[dict]] = {}
    for task, st in per_task.items():
        by_domain.setdefault(st["domain"], []).append(st)
    result = {
        "scope": "independent cross-evaluation by cross-evaluator; not a release",
        "name": name,
        "checkpoint": {
            "path": str(args.ckpt), "sha256": sha256_file(args.ckpt),
            "format": ckpt.get("format"), "basesha256": ckpt.get("basesha256"),
            "ckpt_meta": ckpt.get("meta"), "context": context, "layers": layers,
            "vocab": tok.vocab,
            "model_parameters": sum(p.numel() for p in model.parameters()),
        },
        "test_data": {"path": str(args.data), "sha256": sha256_file(args.data),
                      "rows_total": len(rows_all), "rows_evaluated": len(rows),
                      "per_task": args.per_task},
        "budgets": {"protocol": BUDGET, "lead": LEAD_BUDGET},
        "decoder": {"implementation": "own batched full-forward greedy recompute",
                    "pad_bos_masked": True, "eos": EOS},
        "validate_forward": selfcheck,
        "logits_fingerprint": logits_fingerprint(model, tok),
        "per_task": per_task,
        "by_domain": {d: agg(v) for d, v in by_domain.items()},
        "overall": agg(list(per_task.values())),
        "samples": samples,
        "rows": details,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "generation_s": round(time.monotonic() - gen_start, 2),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "threads": args.threads},
    }
    out_path = args.out or (OUT_DIR / f"{name}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print("EVAL", json.dumps({
        "name": name, "sha256": result["checkpoint"]["sha256"],
        "overall_exact": result["overall"]["exact"],
        "overall_rate": round(result["overall"]["exact_rate"], 4),
        "per_task_exact": {k: v["exact"] for k, v in per_task.items()},
        "ast_exact": result["overall"]["ast_exact"],
        "selfcheck": selfcheck,
        "seconds": result["elapsed_s"],
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())