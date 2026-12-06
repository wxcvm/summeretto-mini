# Sprint 56 — content-weighted summary ablation

Start from verified Sprint55 expanded SHA256 9fca3ea8794dcf68962a7b03fe67a701dc5105cee13f92da5a42301ad8885126. Both arms use 256-token recent-dyadic blocks, 6624 vocabulary, context field 32768, 10691392 parameters (256 extra salience parameters; control freezes them). Positive bounded salience weighting, initialized to one; inherited AdamW state for original parameters, new group LR .01, original LR .00015. Six updates per arm, schedule 256/768/1024/1024/768/1024, ten balanced labels, microbatch two, seeds 5656+i. 48640 input tokens and 60 supervised targets per arm. CPU two threads deterministic algorithms. Training 14.47749 and 15.09029 seconds. Learned salience max absolute value .04374818; control zero. Final training loss 2.311418 vs 2.311373.

| Length | Baseline /20 | Frozen /20 | Learned /20 |
|---|---:|---:|---:|
|128|17|18|18|
|512|18|16|16|
|1024|2|5|5|
|2048|2|2|2|

Evaluation seed 56991, two established templates; full vocabulary argmax. The learned weights do not improve accuracy versus frozen control. At 2048 both stay at chance and at 512 both regress. The baseline also uses block 256, not the original Sprint55 1024 block architecture. No independent language quality assessment, one seed, no generic long-context claim. 44 local tests pass (Sprint43–56 subset), not full historical suite. Full and weights-only tensors and metadata match; finite logits, tied weights, 126/130 optimizer slots. No release promotion. Keep Sprint55 candidate. No weights committed, no 102M recovery, 8192 vocabulary, 128K update or effective 256K context.

Frozen resume SHA256 62bb160b45b2a83ee4f189eed2fb9f6e5741b1a4b9bf52f3fae8584d0f13b884; weights 029859ea92eb3c2012f86f0b502b89b32af24ac715375921633fed7423a60f4b.
Learned resume SHA256 07349ce08e2a7cb9cb0ef0b74fdf047c4850fb2ed00f8dd17db98810b699b106; weights f0cdd8988549c40799d534207b86acbd1ef7900941bf917b5dbac94967aa2903.

Reproduce: python train56.py --checkpoint PATH_TO_SPRINT55_EXPANDED --expected-sha 9fca3ea8794dcf68962a7b03fe67a701dc5105cee13f92da5a42301ad8885126 --out outputs/s56-learned --steps 6 --learn
Omit --learn and use a separate directory for frozen control.
Evaluate with --checkpoint PATH --eval 1024; use --baseline for original checkpoint. Repeat each length separately.
