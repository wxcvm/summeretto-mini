# Sprint 37 — real 100M CPU training smoke test

Fresh model, not a continuation of learned weights. Reused actual 312-token tokenizer from Sprint 36 balanced checkpoint SHA256 15b45c5ca2546966edf66e7177c824f29d0d27808609a03d03279a848fae2f43. Modified PLAN100 vocabulary from 16384 to 312 to avoid untrained vocabulary padding. 12 layers, width 512, 8 heads/2 KV heads, FFN 640, eight experts top-2. Actual independent parameters 102457856. Context 256, four AdamW updates with batch one, lr .0003, foreach=False, 1024 target tokens total. CPU two threads, PyTorch 2.10.0+cpu, Linux 4 GiB container limit, seed 3737 and holdout seed 3738. Peak process RSS 1953.515625 MiB; training loop 3.250737 seconds on this runtime only (excludes setup, evaluation, saving). All steps finite. Embedding maximum absolute change .00120318145. Saved FP32 checkpoint reloaded using mmap and meta assignment, explicitly restored tied output embedding, matching logits on the final batch.

| Metric | Before | After |
|---|---:|---:|
| Source loss | 5.678018 | 3.747694 |
| Source correct /512 | 13 | 155 |
| Docs loss | 5.742278 | 3.811708 |
| Docs correct /512 | 11 | 114 |

Nine previously used CPython modules for training, tokenize and argparse for holdout, two 256-token windows per category. Source hashes and local PSF license hash in results.json. 102/102 local tests passed. Single seed, four steps, tiny holdout, no retention or executable code evaluation, no evidence of general intelligence or effective long-context retrieval. Fresh checkpoint does not inherit prior math ability. No promotion or public weight distribution. Applicable source licenses/notices and distribution rights require review. No 3B or 256K validation.

Checkpoint SHA256 5e0b99a619ba5f4d2070a92e6741c14386a3055f92ac5e52738cccfd836ea932.

Reproduce: python scale37.py --checkpoint PATH_TO_SPRINT36_BALANCED --out outputs/sprint37 --steps 4
