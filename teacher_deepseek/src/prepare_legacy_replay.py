"""Build the legacy-text replay file used by train_teacher.py.

Replay keeps the Sprint 05 base model from forgetting the prose/Chinese/code
domains while it is fine-tuned on the new curriculum.  The text is taken from
the project's own earlier training material (v4.56-era `previous.json`,
`new.json`, `corpus.json`, `zh_train.txt`), **training splits only**; the old
validation and test splits are deliberately excluded so that this replay cannot
re-introduce earlier holdouts into training.

The generated file is NOT committed to the public repository: the underlying
archive has no cleared distribution license (see docs/DATA_POLICY.md).  It is
reproducible locally from the handoff supplement package and its SHA-256 is
recorded in every training record and in the teacher report.

Usage:
  python prepare_legacy_replay.py \
      --legacy-dir /root/workspace/work/baseline/legacy \
      --out teacher_deepseek/replay/legacy_replay.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def load_json(path: Path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--legacy-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    texts: list[tuple[str, str]] = []  # (source, text)

    previous = load_json(args.legacy_dir / "previous.json")
    for domain in ("zh", "en", "code"):
        for t in previous["train"].get(domain, []):
            texts.append((f"previous.train.{domain}", t))

    new = load_json(args.legacy_dir / "new.json")
    for domain in ("zh", "en", "code"):
        for t in new["train"].get(domain, []):
            texts.append((f"new.train.{domain}", t))

    corpus_path = args.legacy_dir / "corpus.json"
    if corpus_path.exists():
        for doc in load_json(corpus_path):
            if doc.get("split") == "train":
                texts.append((f"corpus.{doc.get('id', 'unknown')}", doc["text"]))

    zh_path = args.legacy_dir / "zh_train.txt"
    if zh_path.exists():
        for i, line in enumerate(zh_path.read_text(encoding="utf-8").splitlines()):
            line = line.strip()
            if line:
                texts.append((f"zh_train.line{i}", line))

    # De-duplicate exact repeats, keep first provenance.
    seen = set()
    rows = []
    for source, text in texts:
        if not text or not text.strip():
            continue
        if text in seen:
            continue
        seen.add(text)
        rows.append({"text": text, "source": source})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    h = hashlib.sha256()
    with open(args.out, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    summary = {
        "out": str(args.out),
        "documents": len(rows),
        "chars": sum(len(r["text"]) for r in rows),
        "sha256": h.hexdigest(),
        "sources": sorted({r["source"].split(".")[0] for r in rows}),
        "excluded": ["previous.val", "previous.test", "new.test",
                     "fresh.val", "fresh.test", "sprint05/06/07 test sets"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())