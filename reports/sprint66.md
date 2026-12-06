# Sprint 66 — 77.70M depth expansion

Verified Sprint65 resume SHA256 d12ee50949165d2ec717c2d7b0f20a2272f09002ca15e4fd65f075ad25585591 and weights SHA256 50eb73e9bed62b6ffd4d7ca3248c321e4185b8a2a552c87a0756ba5567db9706. Expand 20 to 30 layers with ten identity-initialized blocks. 77,695,104 independent parameters, 67,427,968 trainable. First four layers frozen and verified unchanged; fixed old-token probe maximum logit error zero. All 498 inherited AdamW state slots transferred by name and checked for exact tensor equality; 802 slots after training. Vocabulary 10805, configured context 32768, all1024 recent-dyadic attention. Same train64 checkpoint schema and loader. Seed 6666, LR .000075, CPU two threads, PyTorch 2.10.0+cpu, deterministic algorithms. Eight updates, source/Chinese/addition/recall repeated twice, 7288 input positions including padding, 772 supervised targets. Training loop 19.773048278 s.

| Metric | Sprint65 | Sprint66 |
|---|---:|---:|
| Source BPB | 4.119762071659265 | 4.096993610285529 |
| Chinese arithmetic text BPB | 3.5906714199661693 | 3.4964829315250614 |
| Exact arithmetic /46 | 3 | 3 |
| Two-digit addition /24 | 0 | 0 |
| Recall128 /20 | 18 | 18 |
| Recall512 /20 | 17 | 17 |
| Recall2048 /20 | 10 | 10 |

Reused Sprint63 held source/Chinese text sets (1984/795 bytes) and Sprint58 task evaluation. Prior task scores from Sprint65 report, not rerun. Independent evaluation initially timed out; rerun in separate processes by length and template using probe66.py, all results recovered. 2048 alternate template only 2/10 (standard 8/10). No arithmetic breakthrough or recovery of Sprint64's 11/20 recall2048. One seed, small repeated dev set, no equal-compute control. 59/59 existing local tests (Sprint43–64 subset), not full historical suite. Independent reload verified full/weights-only tensors and attention metadata, tied embeddings, frozen prefix 4, 802 optimizer slots, finite logits. No exact split continuation test. No 16384 vocab, 102M recovery, 128K update, or effective 256K context. Experimental candidate; keep Sprint64 rollback, no release promotion. No weights committed. Review CPython notices before redistribution.

Resume SHA256 0cdbd27a34296c43b9d0e6d4fd98408dc9b6dd524c81564f66c64ae1cfcaec4a.
Weights SHA256 ede938b047e36b47c97c0fcca681d9ba49d5bc3f53f75c72cd9a6056631fe790.

Reproduce: python train66.py --checkpoint PATH_TO_SPRINT65 --expected-sha d12ee50949165d2ec717c2d7b0f20a2272f09002ca15e4fd65f075ad25585591 --out outputs/s66 --extra 10 --steps 8
Evaluate: python probe66.py outputs/s66/weights-only.pt math
For recall: python probe66.py outputs/s66/weights-only.pt 2048 1 (repeat for 128,512,2048 and template flags 0,1).
Reload: python probe66.py outputs/s66/resume.pt reload
