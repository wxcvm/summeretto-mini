# Sprint 41 — independent-process continuation, 1024-token fallback

The Sprint 40 102M checkpoint was not mounted in the current runtime; its reports and code were available. Do not claim 102M continuation or 4096 vocabulary expansion. Fallback to verified Sprint 31 weighted checkpoint SHA256 42a865ad53a11442f7f7983dabec808155eaf4ebd2b46e9845a6ee0b09b29fbb. 10287168 independent parameters, vocabulary 312, original context 48 increased to 1024. Local model code reconstructed from GitHub source and older source archive because Git clone DNS failed; only the three new local tests were run, not the whole suite. First legacy import initializes optimizer. CPU PyTorch 2.10.0+cpu, 2 threads, deterministic algorithms, lr .0001, seed 4141. Train on local CPython source (nine modules, 264 windows); decimal and stringprep held out (four sampled windows). Source hashes in local comparison.json. Each arm uses four updates with 1024 targets each; split 2+2 in separate processes versus continuous 4; total 8192 target tokens. All model tensors, optimizer states, RNG and resume metadata exactly equal. Local new tests 3/3 pass.

| Held-out metric | Before | After 2 | After 4 |
|---|---:|---:|---:|
| Loss | 6.098075 | 5.921117 | 5.756205 |
| Correct /4096 | 312 | 318 | 329 |

Checkpoint second/resume.pt: 123603597 bytes, SHA256 88ecdc5af49958eacfca3e146cb17200d555a9804f84bb32e1480ab9f9f49305. Continuous checkpoint archive hash differs despite equal tensor contents. Source/runtime manifest verified, unknown optimizer formats rejected instead of silently resetting. Atomic replacement with file fsync, not power-loss/concurrent writer proof. No Sprint40 optimizer migration, no new vocabulary, no 102M or 256K semantic recall validation. Single seed, small evaluation, no general code-generation claim. No weights published to GitHub.

Reproduce with trusted local checkpoint:
python resume41.py --checkpoint PATH_TO_SPRINT31 --out outputs/s41-first --steps 2
python resume41.py --checkpoint outputs/s41-first/resume.pt --out outputs/s41-second --steps 2
python resume41.py --checkpoint PATH_TO_SPRINT31 --out outputs/s41-continuous --steps 4

Next priority: recover verified Sprint40 checkpoint and explicitly migrate its optimizer schema; persist a durable user-controlled checkpoint before claiming further 102M training.
