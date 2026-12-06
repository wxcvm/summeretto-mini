# Sprint 69 — 16384 vocabulary growth on the 103M model

Verified Sprint68 split resume SHA256 02522d74c7abb8a6d186910407b7204a3479508c12897076d3295567155c9dde and weights 061344e775a16f20624cb2379d5bf259ebf79a36ba5db6f68e228633d54fadf8. Completed missing Sprint68 2048-token recall evaluation independently: standard 8/10, alternate 2/10, total 10/20, unchanged from Sprint67. Expand 10805 -> 16384 vocabulary, 5579 added BPE merges, no new Unicode chars. Independent params 103362944 -> 103720000; 40 layers, width64, configured context 32768, same all1024 recent-dyadic architecture. Migrate tied embeddings and embedding AdamW moments by explicit named optimizer mapping; old rows preserved, new moment rows zero, new BPE rows initialized from constituent means. Fixed old-ID mapped logit error 1.1920928955078125e-7 (one probe; no guarantee of unchanged softmax or retokenized input). Preserve four frozen prefix layers exactly. All 1118 existing optimizer slots retained. Reset Sprint68 curriculum cursor for changed tokenizer, not exact continuation of Sprint68 recipe.

CPU PyTorch 2.10.0+cpu, two threads, deterministic algorithms, inherited LR .000075, seed 6969. Four updates, three source and one synthetic Chinese arithmetic-text batch, 801 input and supervised tokens. Training loop 7.552430683 s. Use available local CPython modules from explicit manifest, hash each selected module in results. Held wave/netrc (aifc unavailable in this runtime), 2048 UTF-8 bytes, and 8 synthetic Chinese texts, 796 bytes. Held only relative to current recipe, not guaranteed unseen across previous sprints.

| Metric | Original | Migrated | Trained |
|---|---:|---:|---:|
| Source BPB | 3.60862924 | 3.74022718 | 3.71689627 |
| Chinese text BPB | 3.18382646 | 3.31896253 | 3.26601375 |
| Source tokens | 776 | 771 | 771 |
| Chinese text tokens | 348 | 348 | 348 |

Training partially recovers prediction-loss regression after expansion; both domains still worse than original. Reused Sprint58 recall2048 evaluated independently on new weights: standard 8/10, alternate 2/10. New candidate's arithmetic generation and 128/512 retrieval not reevaluated this round. No general quality or arithmetic improvement claim. 63/63 local tests (Sprint43–69 subset, not whole repository). Independent reload confirmed tied weights, identical full/weights-only tensors, matching attention metadata, 1118 AdamW slots, frozen prefix four and finite logits. No exact split-resume test for changed recipe, no matched training-only control, one seed, four updates. Retain Sprint68 rollback; no release promotion. No 200M expansion, 128K actual update or effective 256K context. No weights committed. Review CPython license notices before redistribution.

Resume SHA256 7b4fbdb6cac8c41bf339769bcbb2415f2834a6b7802db22dad4f90b050bfaeb2.
Weights SHA256 9194f59f02ad15e6fa239645f678d55de19c5169251e389b3a889468ccd8af0f.

Reproduce: python train69.py --checkpoint PATH_TO_SPRINT68_SPLIT --expected-sha 02522d74c7abb8a6d186910407b7204a3479508c12897076d3295567155c9dde --out outputs/s69 --size 16384 --steps 4
Reload: python probe66.py outputs/s69/resume.pt reload
Recall: python probe66.py outputs/s69/weights-only.pt 2048 0 (repeat with 1).
