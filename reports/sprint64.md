# Sprint 64 — 31.49M depth expansion with optimizer migration

Verified Sprint63 full checkpoint SHA256 fc0146f5f854b0220679a483ef110b23b34664c833e85e710013fbbf4a064d59. Expand 8 to 12 layers with identity-initialized residual blocks; independent parameters 21225856 -> 31492992. Fixed old-token logit maximum error 0, one probe only. Vocab unchanged 10805, context configured 32768, all1024 recent-dyadic attention. Keep first four layers frozen (verified unchanged), train all eight later layers plus tied embedding and final norm, 21225856 trainable parameters. Restore prior trainable-only optimizer; transfer all 123 existing AdamW states by parameter name, verify exact tensor equality, initialize new slots lazily. 250 slots after updates. LR explicitly reduced to .000075. CPU two threads, PyTorch 2.10.0+cpu, deterministic algorithms, seed 6464. Eight actual updates: source, Chinese text, addition, recall repeated twice (128/512 recall lengths); 7228 input positions including padding and 711 supervised targets. Training loop 7.155217993 seconds, excludes setup/evaluation.

| Metric | Before | After |
|---|---:|---:|
| Source BPB | 4.19575222 | 4.15454801 |
| Chinese arithmetic text BPB | 3.85781204 | 3.72942513 |
| Exact arithmetic /46 | 3 | 3 |
| Two-digit addition /24 | 0 | 0 |
| Recall 128 /20 | 18 | 18 |
| Recall 512 /20 | 17 | 17 |
| Recall 2048 /20 | 11 | 11 |

Source and Chinese evaluation reuse Sprint63 held sets (1984 and 795 bytes), canonical token BPB. Independent weight-only evaluation reuses Sprint58 dev tasks; baseline task scores from Sprint63 report, not freshly measured. Small correlated tests, single seed, no equal-compute control, no evidence of general arithmetic improvement. 59/59 local tests (Sprint43–64 subset, not full repository). Independent reload verified model state equality, matching attention metadata, tied embedding, frozen prefix 4, all 250 optimizer states restored and finite logits. Exact split-vs-continuous training not yet tested. Checkpoint loader validates named optimizer order for Sprint64; use train64.load, not train43.migrate. New run seeds deliberately reset for new curriculum; not exact continuation. No 16384 vocabulary, 102M recovery, 128K update or effective 256K context. Retain earlier rollback checkpoints, no release promotion. Weights not committed. Review CPython source license notices before distribution.

Resume SHA256 8de974ed7de080a7b09e3e5e7247609108d6119484325902f841121e339decef.
Weights SHA256 a02c5db8f425992881e374706e7d6914c572de069472c29398f8c3d60e106ed9.

Reproduce: python train64.py --checkpoint PATH_TO_SPRINT63 --expected-sha fc0146f5f854b0220679a483ef110b23b34664c833e85e710013fbbf4a064d59 --out outputs/s64 --extra 4 --steps 8
Independent eval: python eval63.py outputs/s64/weights-only.pt
