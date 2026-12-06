# Sprint 44 — 4096-token training and recall diagnostic

Verified Sprint43 checkpoint SHA256 516376caede744563179847842166ca9f5eb7e705715b771afb86374f8e52fe6. Continue 10M fallback; 102M checkpoint unavailable. Actual vocabulary 4096 -> 6624 with 2528 additional corpus-derived merges (target 8192, stopped at frequency threshold). Actual independent params 10691136. Inherited AdamW state via Sprint43 migration. Two CPU updates, full 4096-token sequences, 8192 targets total; one code and one Chinese arithmetic batch, two threads, deterministic algorithms. Train modules typing, dataclasses, inspect, pydoc, argparse, tokenize, collections/__init__; gzip and bz2 held out for this recipe. Source hashes in local results. Some train modules were used as development holdouts in earlier experiments. No final unseen benchmark claim.

| Metric | Migrated before | After |
|---|---:|---:|
| Source BPB (8 snippets, 2048 UTF-8 bytes, 954 tokens) | 6.198640 | 6.082359 |
| Next-digit recall at 128 tokens /4 | 1 | 1 |
| Next-digit recall at 1024 tokens /4 | 0 | 0 |
| Next-digit recall at 4096 tokens /4 | 0 | 0 |

Recall is unrestricted vocabulary argmax for one digit after a repeated filler sequence; four examples reuse the same labels across lengths. Not complete answer generation or a robust benchmark. No retrieval-specific training in this run. No effective 4K recall established. No old-vocabulary BPB comparison; one seed, two updates, no matched control. Six local tests passed (Sprint43 and Sprint44 only), not the entire history. Saved full and weights-only checkpoint tensors match; reload tied weights and finite logits verified. No exact cross-process continuation comparison for this new train44 metadata schema. Current candidate does not replace any release. No 3B/256K claim. No weights or corpus committed; review applicable source licenses before distribution.

Full checkpoint: 128531085 bytes, SHA256 a06cd07843d4ef0b506c9f8aa696d5d48a80559e4b19079071cea952c15dc611.
Weights-only: 42887171 bytes, SHA256 181d6993b990b3983654bfe05ddf61c88c43b92a8d65079656a2cd581fd9102e.

Reproduce: python train44.py --checkpoint PATH_TO_SPRINT43 --expected-sha 516376caede744563179847842166ca9f5eb7e705715b771afb86374f8e52fe6 --out outputs/s44 --steps 2 --size 8192
