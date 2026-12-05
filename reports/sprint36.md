# Sprint 36 — balanced MoE architecture comparison

Two freshly initialized models; Sprint 35 checkpoint used only for tokenizer. Verified its SHA256 0914c8a34295a15b81738f9542523c2fa9ab5b8f249a5aa69df940fd8211b03a. Equal samples and 16 updates each, context 256, 10496 target tokens per arm, seed 3636, holdout seed 3637, AdamW .0005, 2 CPU threads, PyTorch 2.10.0+cpu. Nine existing CPython training modules, fresh module holdout configparser and shlex; four windows per code/doc category. Source hashes and local license hash recorded in results.json. No source or weights committed.

| Metric | Narrow | Balanced |
|---|---:|---:|
| Independent parameters | 10287168 | 10182912 |
| Width / FFN | 64 / 1664 | 256 / 384 |
| Active parameters (estimate) | 2619456 | 3105024 |
| Source loss after | 4.818854 | 3.317313 |
| Source correct /1024 | 345 | 266 |
| Docs loss after | 4.870722 | 3.487419 |
| Docs correct /1024 | 266 | 205 |
| Synthetic zh loss after | 4.952194 | 4.983929 |
| Synthetic en loss after | 4.898061 | 3.684241 |
| Synthetic code loss after | 4.828612 | 3.797232 |

Both reload checks passed. All 100 local unit tests passed. Lower loss does not establish better accuracy or generation. Single seed, equal update budget rather than equal FLOPs, different initialization shapes and effective active counts, tiny synthetic retention and real source holdout. Neither fresh model replaces trained Sprint 35 or earlier candidates. No arithmetic or executable code evaluation in this architecture-only experiment.

100M plan: 12 layers, width 512, 8 heads / 2 KV heads, FFN 640, vocabulary 16384, 8 experts top-2. Meta tensor count 110686720; estimated active 39907840. Meta only, no real weights or new tokenizer trained; 1.649 GiB illustrative 16 bytes/parameter optimizer-related budget excluding activations/runtime. No 3B or 256K effective context established.

Reproduce: python scale36.py --checkpoint PATH_TO_SPRINT35 --out outputs/sprint36 --steps 16
