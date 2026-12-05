# Sprint 40 — 1024-token vocabulary and 512-token continuation

Input Sprint39 expanded checkpoint SHA256 a3d8b5f1ca393c2b94d92ce07c7ae5d385209f37e8f2074da64e0e3fb0f860d3. Vocabulary 768 -> 1024 (246 additional byte BPE merges, 10 observed Unicode characters/punctuation); 102822400 independent parameters. Old rows preserved and mapped, new byte merges initialized by constituent mean, new character rows by old byte-token mean. Fixed old-ID probe mapped-logit max error 0, not preserved softmax distribution. AdamW embedding first/second moments mapped to old rows, new rows zero; shared parameter step retained, other parameter states restored in original parameter order. Old first moment equality and new rows zero explicitly checked. Six real 512-token steps, 3072 targets total, CPU two threads, existing optimizer lr .00015. Save/reload at step 3 within same invocation, restore optimizer and RNG, continue three steps. This does not establish separate-process exact equivalence or a general external resume CLI. 109/109 local tests pass.

| Domain | Old BPB | Expanded before | Expanded after |
|---|---:|---:|---:|
| source | 4.214102 | 4.130585 | 4.019343 |
| docs | 4.575996 | 4.351299 | 4.250559 |
| zh replay | 3.531465 | 3.635012 | 3.543592 |
| en replay | 2.591673 | 2.738297 | 2.624569 |
| code replay | 4.074737 | 4.309718 | 4.070783 |
| zh math text | 7.324923 | 4.371766 | 4.392826 |

Canonical-sequence negative log likelihood bits per UTF-8 byte, excluding EOS, same raw snippets. Chinese math text 262 -> 154 tokens (12 examples, overlapping task families and possible pair overlap with earlier training; not a math reasoning test). Ordinary Chinese text unchanged 107 tokens. New vocabulary learned only from selected training documents and existing arithmetic-generated training examples. CPython source and docstrings from existing local installation; applicable PSF and other source notices and distribution rights must be checked before release. One seed, six steps, four snippets per other domain, no matched training control, no release promotion. Chinese and English replay BPB still slightly worse than original; math BPB worsens slightly after migration. 512-token training does not establish long-context recall. 4096 vocabulary, 3B and 256K effective context not yet attained.

Candidate checkpoint SHA256 8f76389b44cf7522515ed1c0ad8ebec3a16100da798a141209c26a3b63846592. Weights not committed.

Reproduce: python vocab40.py --checkpoint PATH_TO_SPRINT39_EXPANDED --out outputs/sprint40 --steps 6 --size 1024
