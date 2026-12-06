# Sprint 63 — identity-initialized depth expansion and vocabulary growth

Verified Sprint60 resume SHA256 8c8fb07c6eb071763342f9f7e0fc57ee07b53d782feb88687a0058b86bccd8fa. Expand 4 to 8 layers, 8192 to 10805 actual vocabulary (2613 added BPE merges, no new Unicode characters). Target 16384 not attained: repeated-pair pool exhausted. Independent parameters 10791488 -> 21225856. New layers zero attention output and expert down projections; mapped old-token logits maximum error 1.1920928955078125e-7 on one fixed probe. This does not preserve softmax probabilities or guarantee equivalence for retokenized text. Freeze inherited four blocks (verified exact unchanged); train new four blocks, tied embedding/head and final norm, 10958720 trainable params. Fresh AdamW restricted to trainable params, LR .00015, not inherited moments. All1024 recent-dyadic, configured context 32768. CPU two threads deterministic algorithms, seed 6363, eight updates (4 source, 2 Chinese text, 2 addition), 1202 input positions including padding, 1067 supervised targets, 1.182659381s training loop excluding data, migration, save, evaluation.

| Metric | Baseline | Migrated | Trained |
|---|---:|---:|---:|
| Source BPB (1984 bytes) | 4.18675870 | 4.28059164 | 4.19575222 |
| Chinese arithmetic text BPB (795 bytes) | 3.95244127 | 4.00963894 | 3.85781204 |

Source held modules secrets/ipaddress; Chinese eight held examples of established train43 recipe. Source hashes recorded in local results. Source BPB slightly worse than original, better than migrated. Chinese text loss improves, not arithmetic reasoning. Independent weight-only reload evaluated on reused Sprint58 dev suite: exact arithmetic 3/46 (two-digit 0/24), recall 128 18/20, 512 17/20, 2048 11/20; matches Sprint60 reported base, not independently rerun baseline. Small correlated examples, one seed, no matched depth/vocab controls. 57/57 local tests (Sprint43–63 subset, not entire repo). Full and weights-only state tensors and attention metadata exactly match. Independent process restored tied weights and 123 AdamW slots by freezing first four blocks before constructing optimizer over trainable params. Legacy train43.migrate assumes all-parameter optimizer grouping and must not be used for this checkpoint without adaptation. Restore RNG explicitly for continuation; exact split-vs-continuous training not tested. Retain Sprint60 rollback, candidate only; no release promotion. 102M previous checkpoint unavailable, no 128K actual update, no effective 256K context. Weights not committed; review applicable CPython notices before distribution.

Resume SHA256 fc0146f5f854b0220679a483ef110b23b34664c833e85e710013fbbf4a064d59.
Weights SHA256 e2e9e545b9699e81b8d713ba33c4f5bb78919a216a81bebc5f9496ea86f466a9.

Reproduce: python train63.py --checkpoint PATH_TO_SPRINT60 --expected-sha 8c8fb07c6eb071763342f9f7e0fc57ee07b53d782feb88687a0058b86bccd8fa --out outputs/s63 --size 16384 --extra 4 --steps 8
Evaluate: python eval63.py outputs/s63/weights-only.pt
