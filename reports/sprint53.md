# Sprint 53 — layer-wise recent-dyadic attention

Both Sprint52 input checkpoint digests verified. Use expanded checkpoint f165746f9efdc241ab24c9314bd2fca671c84951ce01f9e0c58933ea5d2ef56b as common start. 10691136 independent parameters, vocab 6624, context field 32768. Compare uniform [256,256,256,256] and layer-wise [256,512,256,512]. Same inherited AdamW state, LR .0003, six updates each, schedule [128,512,1024] twice, ten balanced labels per batch, seeds 5353+i, two CPU threads deterministic algorithms. Per arm 33280 input tokens and 60 supervised targets; aggregate 66560 and 120. Training loop 8.709176s control, 7.652423s hybrid (single run, not a performance benchmark; not equal FLOPs).

| Length | Uniform before/after (of 20) | Hybrid before/after (of 20) | Hybrid held template before/after (of 10) |
|---:|---:|---:|---:|
|64|14/18|14/18|7/9|
|128|15/18|15/18|7/9|
|256|15/18|15/18|7/9|
|512|13/19|13/19|6/9|
|1024|2/2|10/12|4/5|

One new distractor seed 53991 per template and length, full-vocabulary argmax, two templates from Sprint51, correlated synthetic cases. Hybrid improvement mostly due to preserving raw K/V across two larger blocks at some layers. No all-512 control, no generic retrieval or language quality claim, no language retention measurement. Single seed. 37/37 local tests (Sprint43–53 subset), not whole repository. New tests verify uniform equivalence, causality and explicit metadata restoration. Both full/weights-only state tensors match, architecture metadata matches, tied embedding, 126 optimizer slots, finite reloaded 1024-token logits and reproduced held template scores (1/10 vs 5/10). New attention53 loader must be used explicitly; no exact separate-process continuation test. No new vocab, no 102M recovery, no 128K training or effective 256K context. Keep both experimental candidates, no release promotion, no weights committed.

Control full SHA256 ca6e1f4630a87a6260e4fce4163be02b37735578d15c6837504d4bc0b7b0d4e0; weights b9b337d864ef56c1d85a0bd16c2f8bfe81a964cd7ce895dc0fee2a1f2a5fcbdb.
Hybrid full SHA256 dce3e39894fc19d5d7e0da0fc5e639cc542c766f29c10e4a1f7faaca86003b9b; weights b77c0cc316305fef5288f44dc5008b218eef0e991782126908487f59ea7d590c.

Reproduce: python train53.py --checkpoint PATH_TO_SPRINT52_EXPANDED --expected-sha f165746f9efdc241ab24c9314bd2fca671c84951ce01f9e0c58933ea5d2ef56b --out outputs/s53-hybrid --blocks 256 512 256 512 --steps 6
For control, use --blocks 256 256 256 256 and separate output directory.
