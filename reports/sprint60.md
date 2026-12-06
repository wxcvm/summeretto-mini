# Sprint 60 — expert-only selective freezing

Verified Sprint57 input SHA256 a845fd366211985bcf3b6831ce7f927e472de4eef0b641f10b30a649815da0bf. Reuse Sprint59 long replay recipe, same seeds, inherited AdamW state, LR .000075, 20 updates, 45562 input positions including padding, 1270 directly supervised targets. Compare with previously saved Sprint59 long-replay control results; per-update domain, length, inputs and targets match. Not a freshly rerun control or multi-seed experiment. Freeze all non-expert parameters, 567872 frozen and 10223616 trainable of 10791488 total. Vocab 8192, context field 32768, all1024 recent-dyadic attention. Frozen tensors verified exactly unchanged. CPU two threads, deterministic algorithms, PyTorch 2.10.0+cpu. Training loop 14.731224 seconds.

| Metric | Base | Sprint59 long | Sprint60 frozen |
|---|---:|---:|---:|
| Source BPB | 4.14586095 | 3.87694045 | 3.90727062 |
| Exact addition /46 | 1 | 4 | 3 |
| Two-digit addition /24 | 0 | 0 | 0 |
| Recall 128 /20 | 18 | 18 | 18 |
| Recall 512 /20 | 17 | 16 | 17 |
| Recall 2048 /20 | 11 | 8 | 11 |

No regression on these three reused recall evaluations; not proof of general retention. Source and one-digit addition improve versus baseline. No two-digit gain. 51/51 local tests (Sprint43–60 subset, not full historical suite). Full and weights-only tensors match, tied embedding, 126 optimizer slots, finite reloaded logits. Frozen flags are not serialized in state_dict; a later training script must explicitly reapply freeze_nonexperts if continuing this recipe. Candidate only, retain Sprint57 rollback. No weights committed, no 16384 vocab, 102M recovery, 128K update or effective 256K context.

Resume SHA256 8c8fb07c6eb071763342f9f7e0fc57ee07b53d782feb88687a0058b86bccd8fa.
Weights SHA256 c468a3f534e1853d51c48b2ec29f59fb3f3eebc300455fdc4d59388111d6cdd1.

Reproduce: python train60.py --checkpoint PATH_TO_SPRINT57 --expected-sha a845fd366211985bcf3b6831ce7f927e472de4eef0b641f10b30a649815da0bf --out outputs/s60 --steps 20 --long-replay
