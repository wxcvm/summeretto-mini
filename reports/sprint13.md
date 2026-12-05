# Sprint 13 — candidate scale tiers

Proposed near-term target: 2,963,450,880 independent dense parameters. Retain existing historical baseline and 7B/10B research targets; no release or change to accepted weights.

| Configuration | Independent parameters | Active convention | INT4 raw GiB | BF16 8K KV GiB | BF16 256K KV GiB |
|---|---:|---:|---:|---:|---:|
| Dense 1B | 1031882752 | 1031882752 | 0.4805 | 0.3125 | 10 |
| Dense 3B | 2963450880 | 2963450880 | 1.3800 | 0.4375 | 14 |
| Dense 7B | 7113805824 | 7113805824 | 3.3126 | 1 | 32 |
| MoE 10B | 9765490688 | 3423703040 | 4.5474 | 0.875 | 28 |

Budget formula verified against actual module shapes on PyTorch meta device. Local 20/20 tests passed. Meta tensors do not store real weights; no training of these full-size configurations and no context capability validation. BF16 KV projections are hypothetical for a cache not yet implemented in moe12. Raw weights exclude metadata, workspace and operating system memory. Full pretraining is not feasible on standard CPU CI. Next engineering milestones: cache correctness, longer-context evaluation, provenance-reviewed corpus and scalable training.
