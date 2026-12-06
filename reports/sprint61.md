# Sprint 61 — retrieval-prioritized gradient projection

Verified Sprint60 checkpoint SHA256 8c8fb07c6eb071763342f9f7e0fc57ee07b53d782feb88687a0058b86bccd8fa. 10,791,488 independent parameters, 10,223,616 trainable expert parameters, 567,872 frozen, vocab 8192. Same starting weights and inherited AdamW state, all1024 recent-dyadic attention, LR .000075, seed 6161, CPU two threads deterministic algorithms. Six paired arithmetic/retrieval updates per arm. Eight addition prompts and ten retrieval labels per step, lengths 128/512/2048 repeated twice. Both arms 54312 input positions including padding, 205 supervised targets; total 108624/410. Control averages gradients; projected arm subtracts conflicting arithmetic component along recall gradient before averaging and clipping. Training time 16.043761 and 15.515350 s, not a speed benchmark. Projection activated 2/6 steps; first raw gradient dot -0.10458706, control combined dot -0.00301750, projected combined dot +0.04927602. Does not guarantee retention after AdamW momentum/preconditioning.

| Metric | Sprint60 reported base | Control | Projected |
|---|---:|---:|---:|
| Exact arithmetic /46 | 3 | 3 | 3 |
| Two-digit arithmetic /24 | 0 | 0 | 0 |
| Recall 128 /20 | 18 | 18 | 18 |
| Recall 512 /20 | 17 | 17 | 17 |
| Recall 2048 /20 | 11 | 11 | 11 |

Same reused Sprint58 dev evaluation; base scores from Sprint60, not fresh rerun. One seed, small correlated test cases, no language source retention measure this round. Both preserve measured recall, neither improves arithmetic, no independent accuracy benefit of projection. Retain Sprint60 baseline. 53 local regression tests pass (Sprint43–61 subset, not full repo). Frozen tensors exactly unchanged. Both saved full and weights-only tensors match, architecture metadata matches, 126 optimizer slots each. Checkpoint tensor deserialization checked, no separate inference or exact continuation check after reload. Freeze must be reapplied on resume. No vocabulary expansion, 102M recovery, 128K update or effective 256K context. No weights committed.

Control resume SHA256 2d89542283442b79f47094c2839fdd7033daa3f61acbbb40f78ba5d91a02172f; weights 7350b58a46a9f48bc7e0f917576daf7c9e8e276a359728ccc2562707940965a5.
Projected resume SHA256 cdbb26e186ab4cb36f63c13015d979960d4e40f20bba5e77aac2adbca09cd568; weights eaae54ef662f750c17810323bf31260137f7f79d85c0141fd19e59a21b595678.

Reproduce: python train61.py --checkpoint PATH_TO_SPRINT60 --expected-sha 8c8fb07c6eb071763342f9f7e0fc57ee07b53d782feb88687a0058b86bccd8fa --out outputs/s61-projected --project --steps 6
Omit --project and use a different output directory for control.
