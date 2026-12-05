# Sprint 19 — structured pointer recall ablation

Local PyTorch 2.10.0+cpu, 2 threads. Separate diagnostic models, not a modification to MiniMoE. Two seeds (1901,1902), tied and untied key/query embeddings; four runs of 160 AdamW steps each, lr=.02, batch 32, 20480 training examples counted across runs. Programmatically computed lookup labels. Train on keys 4..99 and 4/8/16 pairs. Test on fixed random maps generated with seed 1999+pair count: 1408 cases per model per stage, reused across conditions (not independent pooled examples). Test includes seen keys at longer lengths, held-out key IDs 100..131, and all 128 keys. Each value is copied from an explicitly structured candidate list; this is not unrestricted vocabulary generation.

Untied (8448 params), correct before -> after:
- seed 1901: seen 57/768 -> 768/768; unseen 109/512 -> 109/512; mixed 1/128 -> 95/128.
- seed 1902: seen 81/768 -> 768/768; unseen 100/512 -> 100/512; mixed 2/128 -> 95/128.
Tied (4224 params): both seeds, all 1408 correct before and after training. Exact symbolic lookup also solves all cases without training. Tied success is an inductive bias from matching identical token embeddings, not evidence that training learned recall. Untied failure to improve unseen keys limits generalization.

44/44 local unit tests passed. Reproduce: python recall19.py --out outputs/sprint19 . No prior language model weights changed; no semantic memory, 3B training, 256K or release claims. Next: ambiguous/absent keys, provenance-aware abstention and integration only with independent end-to-end evaluation.
