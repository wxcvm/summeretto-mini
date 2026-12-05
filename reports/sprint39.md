# Sprint 39 — tokenizer extension and vocabulary migration

Base: Sprint 38 second/resume.pt SHA256 deb10a70cf22d3c6403bd225664893cde2a103df8696d24530753678d2ab3b22. Extend existing byte BPE by 456 merges, vocabulary 312 -> 768, preserve 53 Unicode characters and remap their IDs. Old embedding rows copied; new merge rows initialized as the mean of their two constituent rows. Tied output restored. Fixed old-ID probe mapped-logit maximum error 0; softmax probabilities are not preserved since vocabulary changes. Actual independent parameters 102457856 -> 102691328.

Two arms each 15 AdamW updates, lr .00015, seed 3939, CPU 2 threads. Both restart optimizer intentionally, use the same 1367 raw UTF-8 training bytes, with 1251 vs 682 target tokens. Training uses short text chunks, configured context 256, not full-length training on every update. Added local CPython modules types, enum, weakref; 12 modules total. Holdout modules ipaddress and ast; three synthetic rehearsal domains. Four fixed snippets per domain. Tokenizer learned from training only, no duplicate-content guarantee. All source hashes and local license hash in results.json. No corpus or weights published.

| Domain | Original tokens | Extended tokens | Original baseline BPB | Control after BPB | Extended after BPB |
|---|---:|---:|---:|---:|---:|
| Source | 640 | 336 | 5.104835 | 4.754623 | 4.243558 |
| Docs | 509 | 295 | 5.198272 | 4.889786 | 4.559584 |
| Synthetic zh | 102 | 102 | 3.254307 | 3.606547 | 3.342475 |
| Synthetic en | 270 | 94 | 5.332504 | 4.948044 | 2.405994 |
| Synthetic code | 145 | 86 | 5.906155 | 5.266268 | 4.101352 |

BPB = canonical token sequence negative log-likelihood in bits divided by UTF-8 byte count, excluding EOS; same raw evaluation snippets per arm. Not marginal text probability over all segmentations. Compare BPB rather than token accuracy across tokenizers. English/code compression improves; Chinese compression unchanged and Chinese BPB worsens versus original untrained-on-this-round baseline despite beating control. One seed, very small dev set, equal raw bytes/updates, not equal FLOPs or tokens. No general language, code execution or long-context claim. 107/107 local unit tests passed. Both candidate checkpoints saved atomically with optimizer and RNG; the new vocab39 checkpoint format does not yet support exact resumption through resume38. No promotion to release. 3B and 256K effective context not validated.

Control SHA256 a5f6da571bbac623d207111cd765dc53839486db4eb8e9fcae84f4518db6627e
Expanded SHA256 a3d8b5f1ca393c2b94d92ce07c7ae5d385209f37e8f2074da64e0e3fb0f860d3

Reproduce: python vocab39.py --checkpoint PATH_TO_SPRINT38_SECOND --out outputs/sprint39 --steps 15
