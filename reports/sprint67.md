# Sprint 67 — 103.36M inherited-weight depth expansion

Verified Sprint66 resume SHA256 0cdbd27a34296c43b9d0e6d4fd98408dc9b6dd524c81564f66c64ae1cfcaec4a and weights SHA256 ede938b047e36b47c97c0fcca681d9ba49d5bc3f53f75c72cd9a6056631fe790. Expand 30 to 40 layers by ten identity-initialized residual blocks. 103362944 independent parameters, 93095808 trainable. Frozen prefix four layers exactly unchanged. Fixed old-token probe logit error zero. All 802 existing AdamW states copied by name and checked for exact tensor equality; 1106 slots after training. Vocabulary 10805, configured context 32768, all1024 recent-dyadic attention. Same train64 checkpoint schema and loader. Seed 6767, LR .000075, CPU two threads, PyTorch 2.10.0+cpu, deterministic algorithms. Four actual updates (source, Chinese text, addition, recall128), 1733 input positions including padding, 402 directly supervised targets. Training loop 9.323785873 seconds excluding setup/save/evaluation. Four steps intentionally chosen to limit resource usage; not equal-compute comparison with earlier eight-step runs.

| Metric | Sprint66 | Sprint67 |
|---|---:|---:|
| Source BPB | 4.09699361 | 4.11032020 |
| Chinese arithmetic text BPB | 3.49648293 | 3.36474417 |
| Exact arithmetic /46 | 3 | 3 |
| Two-digit addition /24 | 0 | 0 |
| Recall128 /20 | 18 | 18 |
| Recall512 /20 | 17 | 17 |
| Recall2048 /20 | 10 | 10 |

Reused Sprint63 held source/Chinese sets (1984/795 bytes), canonical token loss. Independent weight-only evaluation on reused Sprint58 dev tasks. Prior arithmetic/retrieval scores from Sprint66 report, not fresh baseline rerun. 2048 combined evaluation timed out after standard template completed (8/10); alternate independently rerun and completed (2/10). No evidence of general reasoning improvement; source BPB regresses slightly and recall remains below Sprint64 at 2048. 59/59 existing local tests (Sprint43–64 subset, not entire repo). Independent resume reload verifies model tensors and attention metadata match weights-only, tied embedding, frozen prefix 4, 1106 optimizer slots and finite logits. No exact split-vs-continuous test. One seed, small repeated test set, only four updates; this is an experimental actual 103M parameter training milestone, not a fully pretrained 103M model. No 16384 vocab, 128K update or effective 256K memory. Keep prior rollback checkpoints, no release promotion. Weights not committed. Review CPython notices before redistribution.

Resume SHA256 4352f46613c79f626c4f4029ae122d576d166e3c6b15c8eca4fdebe6bf995956.
Weights SHA256 4f6dedaaf797952d1bed609450c432e11f08bc3a20969e1da5d3effb13983b13.

Reproduce: python train67.py --checkpoint PATH_TO_SPRINT66 --expected-sha 0cdbd27a34296c43b9d0e6d4fd98408dc9b6dd524c81564f66c64ae1cfcaec4a --out outputs/s67 --extra 10 --steps 4
Evaluate: python probe66.py outputs/s67/weights-only.pt math
For recall run separately: python probe66.py outputs/s67/weights-only.pt 2048 1 (lengths 128,512,2048, template flags 0,1).
Reload: python probe66.py outputs/s67/resume.pt reload
