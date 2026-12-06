# Sprint 70 — consolidate the 16384-vocabulary checkpoint

Verified Sprint69 resume SHA256 7b4fbdb6cac8c41bf339769bcbb2415f2834a6b7802db22dad4f90b050bfaeb2 and weights 9194f59f02ad15e6fa239645f678d55de19c5169251e389b3a889468ccd8af0f. 103720000 independent parameters, 40 layers, 16384 vocabulary, all1024 recent-dyadic attention, configured context 32768. Same frozen prefix four layers, verified unchanged. Preserve all 1118 AdamW state slots, inherited LR .000075. CPU two threads, PyTorch 2.10.0+cpu, deterministic algorithms. Eight actual updates, schedule source/Chinese/source/recall128 repeated twice, per-step seed 7070+i. 3758 input positions, 1218 directly supervised targets. Training loop 19.483460374 seconds. Reuse Sprint69 source manifest and held evaluation exactly; local CPython source hashes recorded in results. Not guaranteed unseen across previous sprints.

| Metric | Old vocabulary (Sprint69 baseline) | Newly migrated | Sprint69 trained | Sprint70 |
|---|---:|---:|---:|---:|
| Source BPB | 3.60862924 | 3.74022718 | 3.71689627 | 3.67945746 |
| Chinese arithmetic text BPB | 3.18382646 | 3.31896253 | 3.26601375 | 3.14884192 |

Same source 2048 bytes/771 new tokens and Chinese 796 bytes/348 new tokens. Chinese text BPB now below old-vocab baseline; source still worse. Not proof of arithmetic reasoning.

Independent final weight-only inference using probe66.py, repeated Sprint58 dev suite:
- Exact arithmetic 3/46, standard one-digit 1/11, alternate one-digit 1/11, standard two-digit 1/12, alternate two-digit 0/12. The successful two-digit prompt was 26+74=100 with EOS. Compared with Sprint68 reported 3/46 (0/24 two-digit), this is a changed distribution of correct answers, not an overall gain. Sprint69 arithmetic not measured; cannot attribute the individual success to these eight steps.
- Recall128 18/20 (9+9), recall512 18/20 (9+9), recall2048 10/20 (8+2), equal to Sprint68 final scores. Prior 128/512 scores not rerun on Sprint69. Initial combined evaluation timed out after first 512 template; remaining evaluations completed separately.
- Independent full-checkpoint reload verified all tensors match weights-only, tied embeddings, attention metadata, frozen prefix 4, 1118 optimizer slots, finite logits.
- 64/64 local tests (Sprint43–70 subset, not full repo). Single seed, eight updates, small reused dev sets, no matched training-only control, no exact split continuation test for this recipe. Retain Sprint68 rollback and Sprint70 experimental candidate; no release promotion. No 200M expansion, 128K actual training or effective 256K context. No weights committed. Review CPython notices before redistribution.

Resume SHA256 151fdcf8c292952daa72f66e839caeeb314cee8c4563fcb32cfae2807c5c76f5.
Weights SHA256 804c83c02af4fe80784dc92fa8d27b17116796a82387fb3c6469012b28ccb38c.

Reproduce: python train70.py --checkpoint PATH_TO_SPRINT69 --expected-sha 7b4fbdb6cac8c41bf339769bcbb2415f2834a6b7802db22dad4f90b050bfaeb2 --out outputs/s70 --steps 8
Independent evaluation: python probe66.py outputs/s70/weights-only.pt math
Recall: python probe66.py outputs/s70/weights-only.pt 2048 0 (repeat lengths 128,512,2048 and template flags 0,1).
Reload: python probe66.py outputs/s70/resume.pt reload
