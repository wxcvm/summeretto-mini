# Sprint 55 — matched 512/1024-block retrieval ablation

Verified Sprint54 all512 checkpoint SHA256 fac38a4662c0aa553dd190487b3e75e1fd766d8b8b17df666e10662b59858de9. 10,691,136 independent parameters, vocabulary 6624, configured context 32768. Compare uniform 512 and 1024 block attention from identical weights and inherited AdamW state. Lower LR to .00015; three updates per arm, schedule 128/1024/2048, ten balanced labels per step, microbatch two, per-layer activation recomputation, deterministic CPU PyTorch 2.10.0+cpu two threads, seeds 5555+i. Per arm 32000 inputs, 30 supervised targets; aggregate 64000/60. Training loop 12.262080s control, 13.449934s expanded (single observations, not matched FLOPs).

| Length | Control before/after (of 20) | Expanded before/after (of 20) | Expanded alternate template before/after (of 10) |
|---:|---:|---:|---:|
|128|17/17|17/17|8/8|
|512|18/17|18/17|9/8|
|1024|15/15|15/15|6/6|
|2048|3/3|10/10|3/3|

Evaluation uses full vocabulary argmax, one new fixed distractor seed 55991, two existing templates, ten labels each; correlated examples, not a general language or retrieval benchmark. The 2048 gain is present before training: architecture rather than demonstrated learning gain. Both arms regress by one example at 512; no net accuracy gain from updates. 41/41 local tests (Sprint43–55 subset), not complete repository. Both full/weights-only tensors exactly equal within each arm, architecture metadata matches, tied embedding, 126 optimizer slots, finite reloaded logits. No independent language retention measure, no additional training seed, no new vocab, no 102M recovery, no 128K or effective 256K context. Keep both experimental candidates, no release promotion, no weights committed.

Control resume SHA256 1a8b639e6c2b0ec748868412266b34f399d897fea547a4593a0e7913ee020fcc; weights 7bf3cd2a7757535d9a3aaff4f7c54d5dbfacf7f72ab7f612cd6224280c7bab18.
Expanded resume SHA256 9fca3ea8794dcf68962a7b03fe67a701dc5105cee13f92da5a42301ad8885126; weights 1becb4af2d3dcd569809778e5669a02d1b4f0711223d785a9ad8503fb0f5ce84.

Reproduce: python train55.py --checkpoint PATH_TO_SPRINT54_ALL512 --expected-sha fac38a4662c0aa553dd190487b3e75e1fd766d8b8b17df666e10662b59858de9 --out outputs/s55-expanded --block 1024
Use block 512 and another output directory for control.
Evaluate each original and trained checkpoint with the corresponding block: python train55.py --checkpoint PATH --block 1024 --eval 2048
Repeat at lengths 128,512,1024. Evaluation intentionally supports architecture overrides for ablation; it is not a general checkpoint loader.
