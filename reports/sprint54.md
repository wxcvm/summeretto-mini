# Sprint 54 — matched all-512 and hybrid retrieval ablation

Both Sprint53 checkpoint hashes verified. Common starting weights and AdamW state: Sprint53 hybrid SHA256 dce3e39894fc19d5d7e0da0fc5e639cc542c766f29c10e4a1f7faaca86003b9b. 10691136 independent parameters, vocabulary 6624, configured context 32768. Compare [256,512,256,512] with [512,512,512,512]. Same four updates, schedule 256/1024/2048/1024, ten balanced labels per step, LR .0003, seed 5454+i, deterministic algorithms, PyTorch 2.10.0+cpu, two threads. Microbatch two, five accumulation passes per update, per-layer non-reentrant activation recomputation. Auxiliary router objective computed per microbatch, not equivalent to the full-batch auxiliary objective; identical recipe for both arms. 43520 inputs and 40 supervised targets per arm (87040/80 combined), not matched FLOPs. All512 training loop 14.182836 s. Hybrid completed training and checkpoint save but timed out during evaluation; training wall time unavailable. Evaluations recovered independently by sequence length from saved weights. No unsaved updates counted.

|Length|Hybrid before/after (of 40)|All512 before/after (of 40)|All512 alternate template before/after (of 20)|
|---:|---:|---:|---:|
|128|37/34|37/34|18/16|
|512|37/33|37/35|18/16|
|1024|28/29|24/30|10/12|
|2048|4/4|4/6|2/2|

Full vocabulary next-digit argmax, fixed distractor seeds 54991,54992; two established templates; each length 40 correlated synthetic examples, balanced labels. Different seeds from Sprint53; do not compare cross-sprint scores as causal gains. All512 1024 improves from 60% to 75%, short lengths regress and 2048 stays near chance. No claim of 90% 1024 retrieval or general long-context recall. No independent language retention measure, no other training seeds. Both checkpoints loaded successfully for evaluation; full and weights-only model tensors exactly equal, attention metadata matches, 126 optimizer slots each. 39/39 local regression tests (Sprint43–54 subset), not full historical suite. No release promotion, no 128K update, 8192 vocab, 102M recovery or effective 256K context. No weights committed.

Hybrid full SHA256 71dd3683da56781fcd88a68286a97040ae00aad52b0d8f98e1bdea84eb4bf4ba; weights 0099e8912b89be29a33e4aa8186fcc8f709a5c4efc8559231d1e888eecbf7c4c.
All512 full SHA256 fac38a4662c0aa553dd190487b3e75e1fd766d8b8b17df666e10662b59858de9; weights dcb91987dc1a34750eb9fcc759251d6349a3bdcea1f0dd7f0f4de25b978fecd7.

Reproduce:
python train54.py --checkpoint PATH_TO_SPRINT53_HYBRID --expected-sha dce3e39894fc19d5d7e0da0fc5e639cc542c766f29c10e4a1f7faaca86003b9b --out outputs/s54-all512 --blocks 512 512 512 512
For hybrid use --blocks 256 512 256 512 and a different output directory.
python eval54.py outputs/s54-all512/resume.pt 1024
Evaluate each of 128,512,1024,2048 separately. For pre-training all512 baseline evaluate original Sprint53 hybrid checkpoint with --blocks 512 512 512 512.
