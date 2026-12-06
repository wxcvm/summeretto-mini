# Sprint 68 — exact 103M split continuation and pretraining

Verified Sprint67 full SHA256 4352f46613c79f626c4f4029ae122d576d166e3c6b15c8eca4fdebe6bf995956 and weights SHA256 4f6dedaaf797952d1bed609450c432e11f08bc3a20969e1da5d3effb13983b13. Same 103362944 independent parameters, 93095808 trainable, 40 layers, vocab 10805, configured context 32768, all1024 recent-dyadic attention, four frozen prefix layers verified unchanged. CPU PyTorch 2.10.0+cpu, two threads, deterministic algorithms, LR .000075, per-step seed 6868+i, inherited named AdamW states. Train source modules difflib, configparser, collections/__init__, enum (reused CPython corpus modules), synthetic Chinese arithmetic text, balanced 128-token recall. Held text pprint/fractions and 8 synthetic arithmetic texts. Source files hashed in checkpoint manifest. 12-step recipe (8 source, 2 Chinese text, 2 recall), 4459 input positions and 1919 supervised targets per arm; 24 steps and 3838 targets aggregate. Split 6+6 separate processes vs continuous 12. Training loop durations 13.49477+12.13150s and 21.06269s, excluding setup/save/evaluation. Optimizer slots 1106 -> 1118. Both model state tensors, optimizer tensors/options, RNG, config, tokenizer, attention, cursor, records and manifest exactly equal; weights-only files have identical SHA256. Resume files differ because parent provenance differs. Exact result only established for this recipe/runtime, not cross-platform or arbitrary interruptions.

| Metric | Before | After |
|---|---:|---:|
| Source BPB (2052 bytes) | 4.2995415758 | 4.2404515714 |
| Chinese arithmetic text BPB (797 bytes) | 3.3698541178 | 3.1847507158 |
| Exact arithmetic /46 | 3 | 3 |
| Two-digit addition /24 | 0 | 0 |
| Recall128 /20 | 18 | 18 |
| Recall512 /20 | 17 | 18 |
| Recall2048 /20 | 10 | not completed |

Previous arithmetic/recall scores from Sprint67 report. Independent arithmetic and 128/512 inference completed. Evaluation command reached time limit; 2048 not evaluated, so no claim of full retention. Small repeated dev sets, source snippets can overlap earlier historical training, one seed, no matched learning-quality alternative. 61/61 local tests (Sprint43–68 subset, not full historical suite). No new vocabulary, 200M growth, 128K update or effective 256K context. No release promotion or weights committed. Review CPython license notices before redistribution.

Midpoint resume SHA256 49db9ea751f53abad08b3279dbc2ef47fc85324ea51e9489300d23f6c92e4d7d.
Split final resume SHA256 02522d74c7abb8a6d186910407b7204a3479508c12897076d3295567155c9dde.
Continuous resume SHA256 49542b32343e6515436271ccd87719106e2c68a53fce27a0063e6788a766fb78.
Both final weights SHA256 061344e775a16f20624cb2379d5bf259ebf79a36ba5db6f68e228633d54fadf8.

Reproduce with train68.py --checkpoint PATH --expected-sha HASH --out DIRECTORY --steps 6; resume the midpoint with its digest and a separate output directory for another 6. Compare against --steps 12 from original checkpoint via python compare68.py SPLIT_RESUME CONTINUOUS_RESUME. Independent evaluation via probe66.py.
