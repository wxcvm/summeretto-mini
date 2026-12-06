"""Teacher DeepSeek: continued-training harness for Summeretto Mini v5.0 Sprint 05.

The base checkpoint is the only Sprint 05 weight line (1,235,456 parameters,
6 layers, 192-token context).  This script continues full-parameter training on
a frozen, self-authored curriculum (math / code / Chinese / logic) with an
optional legacy-text replay fraction, and records every quantity needed to
reproduce the run.

Reproducibility contract
- fixed python/torch seed, fixed thread count, fixed data order;
- data files are hashed at load time and the hashes are written into the
  result record; test data is never read here;
- checkpoints embed tokenizer, architecture and training metadata;
- the run record includes git revision, library versions, target counts,
  wall time and peak RSS.

This is an experimental branch, not a release.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import resource
import subprocess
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
# Known v5.0 Sprint 05 checkpoints.  Any other base (e.g. a 4-layer capacity
# control) is allowed but its parameter count is recorded instead of asserted.
KNOWN_BASES = {
    "a95d3de2d814931387f36c8731785d99a7a467906e163dea85ac2775666efa21": 1_235_456,  # expanded6 / sprint05.pt
    "59c2a58191428bb1b440d0247ff1656fc89a6b00f74288affb0fd8f2dd1e1cee": 904_704,   # control4 (4 layers)
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_revision() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:  # pragma: no cover - defensive
                raise SystemExit(f"{path}:{lineno}: invalid JSON: {exc}") from exc
    return rows


def encode_example(row: dict, tokenizer: UnicodeHybrid, context: int) -> tuple[list[int], list[int]]:
    """Return (input_ids, labels) with the prompt masked out of the loss."""
    prompt = row["prompt"]
    target = row["target"]
    p = tokenizer.encode(prompt, bos=True)
    t = tokenizer.encode(target, eos=True)
    ids = p + t
    if len(ids) > context + 1:
        raise ValueError(
            f"example {row.get('id')} needs {len(ids)} tokens > context+1={context + 1}"
        )
    x = ids[:-1]
    # ids[i+1] is the prediction target for input position i.  Prompt-internal
    # predictions (positions 0 .. len(p)-2) are masked; the last prompt token
    # predicts the first target token and stays supervised.
    y = [-100] * (len(p) - 1) + ids[len(p):]
    assert len(y) == len(x)
    return x, y


def encode_document(doc: str, tokenizer: UnicodeHybrid, context: int) -> list[tuple[list[int], list[int]]]:
    """Legacy-style document windows (64 tokens), all positions supervised."""
    ids = tokenizer.encode(doc, bos=True, eos=True)
    out = []
    for i in range(0, len(ids) - 1, 64):
        chunk = ids[i:i + 65]
        if len(chunk) < 2:
            continue
        out.append((chunk[:-1], chunk[1:]))
    if not out:
        out.append(([BOS], [EOS]))
    return out


def pad_batch(items: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(len(x) for x, _ in items)
    x = torch.full((len(items), n), PAD, dtype=torch.long)
    y = torch.full((len(items), n), -100, dtype=torch.long)
    for i, (a, b) in enumerate(items):
        x[i, :len(a)] = torch.tensor(a, dtype=torch.long)
        y[i, :len(b)] = torch.tensor(b, dtype=torch.long)
    return x, y


@torch.no_grad()
def evaluate_loss(model: torch.nn.Module, items: list[tuple[list[int], list[int]]], batch_size: int = 32) -> dict:
    model.eval()
    loss_sum = 0.0
    tok = 0
    correct = 0
    for i in range(0, len(items), batch_size):
        x, y = pad_batch(items[i:i + batch_size])
        logits = model(x)
        m = y != -100
        loss_sum += float(F.cross_entropy(logits[m], y[m], reduction="sum"))
        tok += int(m.sum())
        correct += int((logits[m].argmax(-1) == y[m]).sum())
    return {
        "loss": loss_sum / max(tok, 1),
        "token_accuracy": correct / max(tok, 1),
        "tokens": tok,
        "n": len(items),
    }


@torch.no_grad()
def generate(model: torch.nn.Module, tokenizer: UnicodeHybrid, prompt: str,
             max_new: int = 64) -> dict:
    model.eval()
    ids = tokenizer.encode(prompt, bos=True)
    generated: list[int] = []
    for _ in range(max_new):
        logits = model(torch.tensor([ids], dtype=torch.long))[0, -1].clone()
        logits[:2] = -torch.inf  # never emit PAD/BOS
        nxt = int(logits.argmax())
        if nxt == EOS:
            break
        ids.append(nxt)
        generated.append(nxt)
    try:
        text = tokenizer.decode(generated)
        valid = True
    except UnicodeDecodeError:
        text = tokenizer.decode(generated, errors="replace")
        valid = False
    return {"text": text, "tokens": len(generated), "valid_utf8": valid}


def normalize_answer(text: str) -> str:
    return " ".join(text.strip().split())


@torch.no_grad()
def exact_match_snapshot(model, tokenizer, rows: list[dict], per_domain: int,
                         max_new: int) -> dict:
    by_domain: dict[str, list[dict]] = {}
    for r in rows:
        by_domain.setdefault(r["domain"], []).append(r)
    out = {}
    for domain, items in by_domain.items():
        items = items[:per_domain]
        hits = 0
        examples = []
        for r in items:
            g = generate(model, tokenizer, r["prompt"], max_new=max_new)
            ok = normalize_answer(g["text"]) == normalize_answer(r["target"])
            hits += int(ok)
            if len(examples) < 4:
                examples.append({"prompt": r["prompt"], "target": r["target"],
                                 "output": g["text"], "exact": ok})
        out[domain] = {"n": len(items), "exact": hits,
                       "exact_rate": hits / max(len(items), 1), "examples": examples}
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True, help="Sprint 05 checkpoint")
    ap.add_argument("--data-dir", type=Path, default=PKG / "data")
    ap.add_argument("--replay-file", type=Path, default=PKG / "data" / "legacy_replay.jsonl",
                    help="jsonl of {\"text\": ...} documents for replay; empty disables replay")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=505)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--replay-frac", type=float, default=0.25)
    ap.add_argument("--val-every", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=0,
                    help="print a progress line every N steps (0 disables)")
    ap.add_argument("--val-gen-per-domain", type=int, default=0,
                    help="greedy exact-match snapshot on validation (0 disables)")
    ap.add_argument("--save-at", default="",
                    help="comma separated steps at which to also save a checkpoint")
    ap.add_argument("--tag", default="c6", help="arm tag used in output file names")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=64)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ---- base checkpoint -------------------------------------------------- #
    base_sha = sha256_file(args.base)
    ckpt = torch.load(args.base, map_location="cpu", weights_only=True)
    tokenizer = UnicodeHybrid(ckpt["chars"], ckpt["merges"])
    context = int(ckpt["context"])
    layers = int(ckpt["layers"])
    model = Dense(tokenizer.vocab, context=context, layers=layers)
    model.load_state_dict(ckpt["state"])
    n_params = sum(p.numel() for p in model.parameters())
    if base_sha in KNOWN_BASES and n_params != KNOWN_BASES[base_sha]:
        raise SystemExit(f"unexpected parameter count {n_params} != {KNOWN_BASES[base_sha]}")
    save_at = {int(x) for x in str(args.save_at).split(",") if x.strip()}
    if tokenizer.vocab != 1706:
        raise SystemExit(f"unexpected vocab {tokenizer.vocab} != 1706")

    # ---- data ------------------------------------------------------------- #
    train_path = args.data_dir / "train.jsonl"
    val_path = args.data_dir / "val.jsonl"
    train_rows = load_jsonl(train_path)
    val_rows = load_jsonl(val_path)
    train_hashes = {"train.jsonl": sha256_file(train_path), "val.jsonl": sha256_file(val_path)}

    # Freeze check: if the data package ships a manifest, the trainer refuses to
    # run when train/val no longer match the frozen hashes.
    manifest_path = args.data_dir / "manifest.json"
    manifest_freeze = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for split in ("train", "val"):
            frozen = manifest.get("splits", {}).get(split, {}).get("sha256")
            if frozen and frozen != train_hashes[f"{split}.jsonl"]:
                raise SystemExit(f"frozen {split} hash mismatch: {train_hashes[f'{split}.jsonl']} != {frozen}")
        manifest_freeze = {
            "test_frozen": manifest.get("config", {}).get("test_frozen"),
            "test_sha256": manifest.get("splits", {}).get("test", {}).get("sha256"),
            "generator_sha256": manifest.get("generator_sha256"),
        }

    train_items = [encode_example(r, tokenizer, context) for r in train_rows]
    val_items = [encode_example(r, tokenizer, context) for r in val_rows]

    replay_items: list[tuple[list[int], list[int]]] = []
    replay_meta = {"enabled": False}
    if args.replay_frac > 0 and args.replay_file and args.replay_file.exists():
        docs = load_jsonl(args.replay_file)
        for d in docs:
            replay_items.extend(encode_document(d["text"], tokenizer, context))
        replay_meta = {
            "enabled": True,
            "file": args.replay_file.name,
            "sha256": sha256_file(args.replay_file),
            "documents": len(docs),
            "windows": len(replay_items),
        }

    before_val = evaluate_loss(model, val_items)
    print("START", json.dumps({"params": n_params, "vocab": tokenizer.vocab,
                                "context": context, "layers": layers,
                                "train": len(train_rows), "val": len(val_rows),
                                "replay": replay_meta, "before_val": before_val},
                               ensure_ascii=False), flush=True)

    # ---- optimizer -------------------------------------------------------- #
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=args.weight_decay)

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / max(args.warmup, 1)
        progress = (step - args.warmup) / max(args.steps - args.warmup, 1)
        progress = min(max(progress, 0.0), 1.0)
        cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * cos)

    # Deterministic example stream: epochs over a seeded shuffle.
    order = list(range(len(train_items)))
    random.Random(args.seed * 7919 + 17).shuffle(order)
    cursor = 0
    rng = random.Random(args.seed * 104729 + 3)

    history = []
    targets = 0
    t0 = time.monotonic()

    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step - 1)

        batch_items: list[tuple[list[int], list[int]]] = []
        n_replay = 0
        if replay_items:
            n_replay = int(round(args.batch_size * args.replay_frac))
        n_cur = args.batch_size - n_replay
        for _ in range(n_cur):
            if cursor >= len(order):
                order2 = list(range(len(train_items)))
                rng.shuffle(order2)
                order = order2
                cursor = 0
            batch_items.append(train_items[order[cursor]])
            cursor += 1
        for _ in range(n_replay):
            batch_items.append(replay_items[rng.randrange(len(replay_items))])

        x, y = pad_batch(batch_items)
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        targets += int((y != -100).sum())

        if args.log_every > 0 and step % args.log_every == 0:
            print("STEP", step, "loss", round(float(loss.detach()), 4),
                  "targets", targets, "elapsed", round(time.monotonic() - t0, 1), flush=True)

        if step in save_at and step != args.steps:
            ck = args.out_dir / f"teacher_deepseek_{args.tag}_seed{args.seed}_step{step}.pt"
            torch.save(dict(format="teacher_deepseek_v1_sprint05_continued",
                            basesha256=base_sha, chars=ckpt["chars"], merges=ckpt["merges"],
                            context=context, layers=layers,
                            state={k: v.detach().clone() for k, v in model.state_dict().items()},
                            meta=dict(seed=args.seed, steps=step, tag=args.tag)), ck)
            print("SAVED", ck.name, flush=True)

        if step % args.val_every == 0 or step == args.steps:
            v = evaluate_loss(model, val_items)
            entry = {"step": step, "lr": opt.param_groups[0]["lr"],
                     "train_loss": float(loss.detach()), "targets": targets,
                     "val": v, "elapsed_s": round(time.monotonic() - t0, 2)}
            if args.val_gen_per_domain > 0:
                entry["val_gen"] = exact_match_snapshot(
                    model, tokenizer, val_rows, args.val_gen_per_domain, args.max_new)
            history.append(entry)
            print("VAL", json.dumps(entry, ensure_ascii=False), flush=True)

    final_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    out_ckpt = args.out_dir / f"teacher_deepseek_{args.tag}_seed{args.seed}.pt"
    payload = dict(
        format="teacher_deepseek_v1_sprint05_continued",
        basesha256=base_sha,
        chars=ckpt["chars"],
        merges=ckpt["merges"],
        context=context,
        layers=layers,
        state=final_state,
        meta=dict(seed=args.seed, steps=args.steps, tag=args.tag, batch_size=args.batch_size,
                  lr=args.lr, replay_frac=args.replay_frac,
                  train_sha256=train_hashes["train.jsonl"],
                  val_sha256=train_hashes["val.jsonl"],
                  replay_sha256=replay_meta.get("sha256"),
                  targets=targets,
                  train_rows=len(train_rows), val_rows=len(val_rows)),
    )
    torch.save(payload, out_ckpt)
    out_sha = sha256_file(out_ckpt)

    # reload check
    reloaded = Dense(tokenizer.vocab, context=context, layers=layers)
    reloaded.load_state_dict(torch.load(out_ckpt, map_location="cpu", weights_only=True)["state"])
    reloaded.eval()
    model.eval()
    xv, _ = pad_batch(val_items[:4])
    logits_a = model(xv)
    logits_b = reloaded(xv)
    torch.testing.assert_close(logits_a, logits_b, atol=0.0, rtol=0.0)
    reload_ok = True

    after_val = evaluate_loss(reloaded, val_items)
    result = {
        "scope": "Teacher DeepSeek experimental branch, continued full-parameter training; not a release, not 7B, not 256K",
        "base": {"path": str(args.base), "sha256": base_sha, "params": n_params,
                 "context": context, "layers": layers, "vocab": tokenizer.vocab},
        "command": sys.argv,
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "warmup": args.warmup,
        "replay": replay_meta,
        "data_manifest": manifest_freeze,
        "data": dict(train_rows=len(train_rows), val_rows=len(val_rows),
                     train_sha256=train_hashes["train.jsonl"],
                     val_sha256=train_hashes["val.jsonl"]),
        "before_val": before_val,
        "after_val": after_val,
        "history": history,
        "targets": targets,
        "checkpoint": {"file": out_ckpt.name, "sha256": out_sha,
                       "size": out_ckpt.stat().st_size},
        "reload_exact": reload_ok,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "threads": args.threads,
            "git": git_revision(),
            "git_branch": subprocess.run(
                ["git", "-C", str(REPO), "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True, text=True).stdout.strip(),
        },
        "wall_seconds": round(time.monotonic() - t0, 2),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }
    result_path = args.out_dir / f"train_{args.tag}_seed{args.seed}.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print("DONE", json.dumps({"ckpt": str(out_ckpt), "sha256": out_sha,
                               "before_val_loss": before_val["loss"],
                               "after_val_loss": after_val["loss"],
                               "seconds": result["wall_seconds"]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())