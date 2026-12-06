# Sprint 43 — 4096 vocabulary, mixed corpus and 2048-token continuation

Verified Sprint 42 full checkpoint SHA256 eb273b070094d90835ad0677daa87c37c54db3e18c59fc5d29aae0da9a8d5efd. Earlier 102M checkpoint still unavailable. Continue fallback 10M branch. New vocabulary 4096 from 3462, 621 actual BPE merges and 13 observed Chinese characters/punctuation. Preserve old rows, map moments and zero new rows, retain shared optimizer step. Fixed old-ID mapped logit max error 2.38419e-7; probabilities are not preserved. Actual parameters 10529344. Full context 2048 for each training step.

Train modules contextlib, tarfile, token, abc. Source holdout graphlib and reprlib, eight 256-character snippets. Program-generated Chinese text from ordered integer pairs 10..99 with sum mod 5 != 0; test 16 sampled pairs with sum mod 5 == 0. Disjoint for this recipe, not guaranteed unseen in historical training. 6480 training sentences; 25 code and 137 Chinese full windows. CPU, two threads, PyTorch 2.10.0+cpu, deterministic algorithms, seed 4343. Two steps per arm, code then Chinese, 4096 targets per arm, 8192 across split and continuous controls.

| Domain | Old BPB | Migrated BPB | After BPB | Old/new tokens |
|---|---:|---:|---:|---:|
| Source | 5.159875 | 5.169927 | 5.077696 | 876/869 |
| Chinese arithmetic text | 9.575809 | 4.735933 | 4.716742 | 1210/698 |

BPB is canonical token negative log likelihood in bits per UTF-8 byte, excluding EOS. Most Chinese gain comes from tokenizer migration, not arithmetic skill. All model/optimizer tensors, RNG, configuration, tokenizer and recipe metadata exactly equal between independent 1+1 processes and continuous 2 steps. Three new local tests passed; full historical suite not locally run. Single seed, only two updates per arm, no matched no-growth quality control or free generation benchmark. No 102M recovery, no 3B or 256K effective recall claim. Source hashes stored in local comparison.json; review applicable PSF notices and distribution rights before release. No weights committed.

Full checkpoint SHA256 516376caede744563179847842166ca9f5eb7e705715b771afb86374f8e52fe6 (126560013 bytes). Weights-only backup SHA256 50aea7c09aa4f0bf0b009229d79209acffae27e8c20393bdae3a4f255c95a779 (42210563 bytes). Save externally to avoid future runtime loss.

Reproduce: python train43.py --checkpoint PATH_TO_SPRINT42 --expected-sha eb273b070094d90835ad0677daa87c37c54db3e18c59fc5d29aae0da9a8d5efd --out outputs/s43 --steps 2

For split continuation use --steps 1 and then the resulting resume.pt with its SHA256, choosing a new output directory.
