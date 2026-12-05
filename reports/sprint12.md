# Sprint 12 — small sparse MoE prototype

Local CPU / single seed 1212. 189,248 independent parameters; 78,656 active parameters by the budget convention. 2 layers, width 64, 8 experts, top-2 routing, context 48, vocabulary 312. Two fresh models trained for 40 steps each, 11,520 target tokens per model, on synthetic templates. Checkpoints reloaded successfully and router weights changed.

| Test group | Loss without aux | Loss with aux=0.05 | Routing CV without aux | Routing CV with aux |
|---|---:|---:|---:|---:|
| Chinese | 3.8402 | 3.8379 | 0.6644 | 0.6448 |
| English | 3.5666 | 3.5569 | 1.2619 | 0.6614 |
| Code | 3.4358 | 3.4106 | 1.1243 | 0.6412 |

Reproduce: python train12.py --steps 40 --out outputs/sprint12

No historical-weight upgrade, no general intelligence evidence, no full-scale training. Synthetic data and one seed limit interpretation. Checkpoints retained locally.
