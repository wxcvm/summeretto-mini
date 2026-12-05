# Sprint 38 — exact CPU checkpoint continuation

Sprint 37 checkpoint SHA256 5e0b99a619ba5f4d2070a92e6741c14386a3055f92ac5e52738cccfd836ea932. 102457856 independent parameters, context 256, CPU PyTorch 2.10.0, 2 threads. Legacy checkpoint lacks optimizer, so initialize AdamW with lr .0002 once. Two separate processes train four steps each; second restores optimizer, RNG, tied weights and step number. Compare to a separate uninterrupted eight-step control with identical step-seeded samples. All model tensors, optimizer tensors and metadata, and RNG tensor exactly equal at step 8. 16 updates across both arms, 4096 target tokens total, 2048 per arm. All 104 local tests passed. First four-step peak RSS 1715.99 MiB; second 1829.54 MiB. Atomic file replacement, no crash/power-loss or concurrent writer validation. Only matching source hashes, selected runtime settings and tokenizer metadata checked; not general cross-device reproducibility.

| Dev set | Start loss | Step 4 | Step 8 | Start/step8 correct out of 512 |
|---|---:|---:|---:|---:|
| Previous code | 3.747694 | 3.440835 | 3.440062 | 155/71 |
| Previous docs | 3.811708 | 3.536139 | 3.407997 | 114/111 |
| Fresh code | 4.039789 | 3.889462 | 3.862856 | 134/94 |
| Fresh docs | 4.005129 | 3.686812 | 3.520342 | 82/58 |

Fresh dev modules dis and pydoc. Same nine CPython training modules; two windows per domain in each dev split. One seed, tiny repeated development evaluation, no semantic skill claims. Do not promote because accuracy declines despite lower loss. Preserve all prior checkpoints. Final resumed checkpoint 1151282328 bytes, SHA256 deb10a70cf22d3c6403bd225664893cde2a103df8696d24530753678d2ab3b22. Weights/optimizer data not published. No 3B or 256K validation.

Reproduce:
python resume38.py --checkpoint PATH_TO_SPRINT37 --out outputs/s38-first --steps 4
python resume38.py --checkpoint outputs/s38-first/resume.pt --out outputs/s38-second --steps 4
python resume38.py --checkpoint PATH_TO_SPRINT37 --out outputs/s38-continuous --steps 8

Compare all model and optimizer tensors and RNG state with torch.equal; checkpoint archive hashes need not match. Only load trusted local checkpoints.
