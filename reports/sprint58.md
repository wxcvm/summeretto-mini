# Sprint 58 — answer-only arithmetic training and learning-rate ablation

Verified Sprint57 input SHA256 a845fd366211985bcf3b6831ce7f927e472de4eef0b641f10b30a649815da0bf. 10,791,488 independent parameters, 8192 vocabulary, configured context 32768, unchanged all-1024 layer-wise recent-dyadic architecture. Optional native causal SDPA fast path for sequences within two blocks, tested for numerical agreement in a small model. Two matched 40-step arms, inherited AdamW state, LR 0.0003 vs 0.000075, CPU two threads, deterministic algorithms, seed 5858. Each arm 28 answer-only arithmetic batches of eight examples, 8 source replay updates and 4 recall updates, 17,049 input positions (including padding), 2,417 supervised targets. Aggregate 80 updates, 34,098 input positions, 4,834 targets. Training-loop elapsed 5.771387 and 5.886591 s, respectively. Arithmetic labels computed independently with integer addition. Held unordered pairs disjoint from this round's training pool by modular split, but overlap with older training cannot be excluded. 11 one-digit and 12 two-digit pairs tested in two templates (46 prompts). Greedy unrestricted vocabulary generation, maximum four tokens, exact match requires canonical answer tokens followed by EOS. Padding excluded from answer loss but not router auxiliary objective.

| Metric | Sprint57 baseline | LR .0003 | LR .000075 |
|---|---:|---:|---:|
| Source BPB | 4.14586095 | 3.54006980 | 3.77191832 |
| Exact addition, standard one-digit /11 | 0 | 0 | 1 |
| Exact addition, alternate one-digit /11 | 1 | 1 | 2 |
| Exact addition, standard two-digit /12 | 0 | 0 | 0 |
| Exact addition, alternate two-digit /12 | 0 | 0 | 0 |
| Recall 128 /20 | 18 | 16 | 18 |
| Recall 512 /20 | 17 | 14 | 17 |
| Recall 2048 /20 | 11 | 7 | 7 |

Source training modules base64, json/decoder, hashlib, csv; eight 512-character evaluation snippets from shutil and tempfile, 4096 UTF-8 bytes, 1564 tokens. Canonical token BPB excludes EOS. Source hashes in local results. Recall seed 58992, established two templates, 20 correlated examples per length. Neither candidate passes retrieval retention; low LR partially protects short-distance retrieval but both regress at 2048. Two-digit generation remains zero. Retain Sprint57 as research baseline; no release promotion. 49 local tests pass (Sprint43–58 subset, not full historical suite). Both full and weights-only state tensors match, tied embedding, 126 optimizer slots, finite logits after reload. No broad generalization, independent multi-seed validation, 16384 vocab, 102M recovery, 128K training or effective 256K context. Weights not committed. High-LR checkpoint/results created before adding explicit --lr metadata; training default was .0003. Final script adds CLI parameter without changing the computation for the default.

High LR resume SHA256 98520dabbc1155be15d252f3b2f1151f926861923dc4cae701a249698ff0d337; weights 4cf7ad614d0dfe133a36909809b3104cfef3693fbcff36dc7b641eb645c80531.
Low LR resume SHA256 701024f5d99f53436ce53f9a2aeaa5c00c8325eda152c736737bdba7bb058bf8; weights 2c27a323bc4f7ea7b6ad7bfc0c20c019c887f54d15f15abbb7c9044d4675aa10.

Reproduce: python train58.py --checkpoint PATH_TO_SPRINT57 --expected-sha a845fd366211985bcf3b6831ce7f927e472de4eef0b641f10b30a649815da0bf --out outputs/s58-low --steps 40 --lr .000075
For high LR use .0003 and another output directory. Review applicable Python source notices before distribution.
