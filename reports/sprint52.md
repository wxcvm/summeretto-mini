# Sprint 52 — matched block-size ablation

Verified Sprint51 resume SHA256 cd00570e27444bceb21a0d773e423c56d8b8d5c09a3aee2570227d1641aac66f. 10691136 independent parameters, vocab 6624, context field 32768. Inherited optimizer. Compare recent-dyadic block 64 and 256 using identical starting weights, 12 updates each, same batches of ten balanced labels, schedule [256,512,128,512] repeated three times, seed 5252, lr .0003, CPU two threads deterministic algorithms. Per arm 42240 input tokens and 120 directly supervised targets, aggregate 84480 and 240. Training loop wall seconds 7.649655 and 8.354108 respectively. Not equal FLOPs.

Free full-vocabulary argmax, two new distractor seeds 52991/52992 per template, 20 cases per template, 40 combined at each length. Same task families as Sprint51, correlated counterfactual examples; not independent general language benchmark.

| Length | Block64 before/after (of 40) | Block256 before/after (of 40) | Block64 held-template before/after (of 20) | Block256 held-template before/after (of 20) |
|---:|---:|---:|---:|---:|
|64|28/32|28/28|14/16|14/14|
|128|28/32|28/29|14/16|14/14|
|256|4/7|28/30|2/2|14/14|
|512|4/4|20/26|2/2|8/12|
|1024|4/4|4/5|2/2|2/2|

Block256 improves 256/512 retrieval largely by changing attention before any training; training further improves combined scores. 1024 remains near chance. Short-length scores below control. Original block64 held source BPB 4.75799084 -> 4.71417843; block256 4.74548323 -> 4.73136999. Two reused 512-character local source snippets, 1024 UTF-8 bytes, 415 tokens, not broad retention evidence. One seed, small synthetic dev set, no release promotion. 35/35 local tests (Sprint43–52 subset); both full and weights-only tensors match and restore with matching attention metadata, tied weights, finite logits, 126 optimizer slots. No exact split continuation test. No new vocabulary, 102M recovery, 128K update, or effective 256K context. Preserve both candidates privately; no weights published.

Block64 resume SHA256 960bfe8d79f8fca742b032ab62f907473d680a03496d956d10c8c62d977fb237; weights 2fb694a0c6c837efd1f3e3251119a0ec234140adabfbf3b71eccc9e8be41e302.
Block256 resume SHA256 f165746f9efdc241ab24c9314bd2fca671c84951ce01f9e0c58933ea5d2ef56b; weights fadb482640188a462fc743a5bcbfb7d7d993e75ad01c7037e00ee6cc3e66a52d.

Reproduce twice with distinct output directories: python train52.py --checkpoint PATH_TO_SPRINT51 --expected-sha cd00570e27444bceb21a0d773e423c56d8b8d5c09a3aee2570227d1641aac66f --out outputs/s52-BLOCK --block BLOCK --steps 12 (BLOCK = 64 or 256).
