# Sprint 48 — causal pooled-history approximation and 32K training

Verified Sprint47 resume SHA256 aa3cce47e1cf9a38b18dd8a07b49405108bc879a5c327a9b856c1f6511cbfd66. 10,691,136 independent parameters, 6624 vocabulary. Experimental 256-token blocks; full causal attention within a block, mean pooled K/V of strictly preceding complete blocks. Approximation loses token detail; not equivalent to dense attention except single block. Effective causal pair count at 32768 tokens: dense 536887296, pooled 6291456 (98.83% fewer); this is permitted logical connections per head/layer, not measured FLOPs or memory. Current batched implementation materializes rectangular summary banks and masks; for fixed block size, summary attention remains quadratic in sequence length, with reduced coefficient. Activation recomputation remains enabled.

One actual 32768-token update, one supervised next-digit target, inherited AdamW, deterministic CPU two threads, PyTorch 2.10.0+cpu. Update time 10.90796 s; whole-process peak RSS 2977.6836 MiB; loss 2.5490263; gradient norm 39.207897; max embedding change 0.0001156628. No comparable 32K full-attention timing. Local tests 18/18 (Sprint43–48 subset), not full historical suite. Full and weights-only model tensors exactly match; both attention metadata match, optimizer nonempty; reloaded weights with explicit install(m,256) produced finite 32K logits.

| Recall input length | Original full baseline | Pooled before | Pooled after |
|---|---:|---:|---:|
| 128 | 6/10 | 6/10 | 6/10 |
| 1024 | 1/10 | 1/10 | 1/10 |
| 32768 | not measured | 1/4 | 1/4 |

32K evaluation separately run using reloaded checkpoints, alternate template, target labels 0,3,6,9, seeds 4890+label. All outputs 9 before/after. No demonstrated semantic 32K recall or quality gain. Small repeated synthetic evaluation, one seed and one supervised target, no matched training control. No 8192 vocabulary, 102M recovery, 3B or 256K effective context. No weights committed. Checkpoint requires explicitly installing pooled attention from metadata; vanilla MiniMoE loading does not automatically activate it. Prior exact-attention checkpoints retained.

Full checkpoint SHA256 a489a03b5b4971df17ee439ba5f26325b81e4c8165a6991e494ec8a5eb1659ba.
Weights-only SHA256 ccb776a05b7c33b744d8ca7ecd1ddcaa6f46ce99017c6c672aa0d43c4da457af.

Reproduce: python train48.py --checkpoint PATH_TO_SPRINT47 --expected-sha aa3cce47e1cf9a38b18dd8a07b49405108bc879a5c327a9b856c1f6511cbfd66 --out outputs/s48 --length 32768 --block 256
