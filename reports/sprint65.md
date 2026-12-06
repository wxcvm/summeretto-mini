# Sprint 65 — 52.03M depth expansion with inherited AdamW

Verified Sprint64 full checkpoint SHA256 8de974ed7de080a7b09e3e5e7247609108d6119484325902f841121e339decef. Expand 12 to 20 layers via eight identity-initialized residual blocks. Independent parameters 31492992 -> 52027264; 41760128 trainable, first four layers frozen and exactly unchanged. Fixed old-token logit error 0 on one probe. Vocabulary unchanged 10805, configured context 32768, all1024 recent-dyadic attention. Inherit 250 AdamW state slots by name, verify tensor equality, 498 slots after training. Use same train64 checkpoint schema and loader; new curriculum seed 6565, LR .000075, CPU two threads, deterministic algorithms, PyTorch 2.10.0+cpu. Eight updates: source, Chinese text, addition and recall twice (128/512), 7276 input positions including padding, 757 supervised targets. Training loop 11.451471295 seconds, excluding setup/evaluation.

| Metric | Sprint64 | Sprint65 |
|---|---:|---:|
| Source BPB | 4.15454801 | 4.11976207 |
| Chinese arithmetic text BPB | 3.72942513 | 3.59067142 |
| Exact arithmetic /46 | 3 | 3 |
| Two-digit arithmetic /24 | 0 | 0 |
| Recall 128 /20 | 18 | 18 |
| Recall 512 /20 | 17 | 17 |
| Recall 2048 /20 | 11 | 10 |

Same Sprint63 held source/Chinese sets (1984/795 bytes). BPB is canonical token prediction loss, not reasoning. Independent weight-only inference on reused Sprint58 evaluation; previous arithmetic and retrieval scores from Sprint64 report, not rerun. One seed, eight updates, no equal-compute control or broad generalization. 2K recall regresses by one case; keep Sprint64 rollback and do not promote. 59 existing local regression tests pass (Sprint43–64 subset; no new test count and not whole repo). Independent reload verifies full and weights-only tensors match, architecture metadata matches, tied embedding, frozen prefix four, 498 optimizer slots, finite logits. Exact continuation not tested. No 16384 vocabulary, recovered 102M checkpoint, 128K update or effective 256K memory. No weights committed. CPython source license notices require review before distribution.

Resume SHA256 d12ee50949165d2ec717c2d7b0f20a2272f09002ca15e4fd65f075ad25585591.
Weights SHA256 50eb73e9bed62b6ffd4d7ca3248c321e4185b8a2a552c87a0756ba5567db9706.

Reproduce: python train65.py --checkpoint PATH_TO_SPRINT64 --expected-sha 8de974ed7de080a7b09e3e5e7247609108d6119484325902f841121e339decef --out outputs/s65 --extra 8 --steps 8
Independent eval: python eval63.py outputs/s65/weights-only.pt
