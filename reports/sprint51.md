# Sprint 51 — balanced counterfactual retrieval curriculum

Verified Sprint50 input SHA256 5c088db42ce9b4f3a35a1d3cbc43bc1e9c5d4d395abcd28d1f451fbe285aadd7. 10691136 independent parameters, vocab 6624, context field 32768, unchanged recent-dyadic block 64. Inherit AdamW state, explicitly set LR .0003. For each step ten equally represented labels with identical distractors, differing only at the source digit. Eight steps each at lengths 64,128,256. 24 updates, 35840 input tokens, 240 supervised targets, seed 5151, CPU two threads, deterministic algorithms. 8.151374 s training loop, whole process peak RSS 1291.1796875 MiB.

Free argmax of full vocabulary, two fixed seeds (51991,51992), 10 labels per seed per template. Held template uses different record/query/filler words, not unseen labels or independent task family.

|Length|Same template before/after (of 20)|Held template before/after (of 20)|Combined before/after (of 40)|
|---:|---:|---:|---:|
|64|8/14|11/14|19/28|
|128|10/16|12/14|22/30|
|256|2/2|2/3|4/5|
|512|2/2|2/2|4/4|
|1024|2/2|2/2|4/4|

At 512/1024 free accuracy remains chance. Short-distance improvement, not general language intelligence or effective long context. Two 512-character local CPython source snippets (glob/fnmatch), total 1024 bytes/415 tokens: BPB 4.86387248 -> 4.75799084, source hashes in results. Too small for retention claims. No matched no-training arm or alternative curriculum control, one training seed, small correlated synthetic cases. No 8192 vocab, 128K update, 256K effective recall or 102M recovery. First unit-test attempt failed due to template-dependent shuffle order; fixed by separate label permutation RNG. 33/33 final local tests (Sprint43–51 subset), not full historical suite. Saved full and weights-only tensors match, architecture metadata matches, 126 optimizer slots, finite reloaded logits, tied embedding. No exact split-vs-continuous experiment for train51, no release promotion. Weights not committed.

Resume SHA256 cd00570e27444bceb21a0d773e423c56d8b8d5c09a3aee2570227d1641aac66f.
Weights SHA256 7685359b8feae35b6be538778fc8f5af307e84f000592078ba23588d0ad5df6a.

Reproduce: python train51.py --checkpoint PATH_TO_SPRINT50 --expected-sha 5c088db42ce9b4f3a35a1d3cbc43bc1e9c5d4d395abcd28d1f451fbe285aadd7 --out outputs/s51 --steps 24 --lr .0003
