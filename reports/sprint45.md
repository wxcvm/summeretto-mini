# Sprint 45 — last-position recall curriculum and 8192-token update

Verified Sprint44 checkpoint SHA256 a06cd07843d4ef0b506c9f8aa696d5d48a80559e4b19079071cea952c15dc611. 10691136 independent parameters, unchanged 6624-token vocabulary, context 8192. Earlier 102M weights not recovered. Inherit AdamW state using train43 migration with unchanged tokenizer. CPU two threads, deterministic algorithms. First 25-step attempt timed out before checkpoint save; discarded. Successful independent 12-step run: eight updates with batch four at 128 tokens, three updates with batch four at 1024, one update with batch one at 8192. 24576 input tokens, 45 directly supervised next-digit targets. Last-position output head avoids constructing all-position vocabulary logits; attention remains full causal attention. Nine local tests pass (Sprint43–45 only), including last-logit equivalence and gradient test.

| Input length | Train-template correct before/after (of 4) | Alternate-template before/after (of 4) |
|---|---:|---:|
| 128 | 1/2 | 2/2 |
| 1024 | 1/1 | 1/1 |
| 8192 | 1/1 | 1/1 |

Unrestricted argmax and digit-restricted results coincide here. At 1024 and 8192 tokens the model emits only one distinct predicted digit per four labels in each template; no effective long-range retrieval demonstrated. Labels 0,3,6,9 reused across lengths, four rotated filler sequences per template, no independent task family. Source BPB on eight reused gzip/bz2 development snippets (954 tokens, 2048 bytes) 6.082359 -> 5.768727, not a general coding claim. No matched control, single seed, only one 8K training update, no full historical test run or exact process-resume comparison. 8192 vocabulary target deferred. No release promotion, no 3B or 256K claim. Weights not committed.

Full checkpoint SHA256 45f66316fd850cd30c9b35a7d3fff207377b99042b8b15e4466a03ca0ff97b42.
Weights-only SHA256 e306729d44a642954e20893cf2ad72ffc5dd9a030d6978daf9e504309c48d732.

Reproduce: python train45.py --checkpoint PATH_TO_SPRINT44 --expected-sha a06cd07843d4ef0b506c9f8aa696d5d48a80559e4b19079071cea952c15dc611 --out outputs/s45
