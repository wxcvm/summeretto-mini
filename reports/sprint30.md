# Sprint 30 — ten-million-parameter FFN scaling

Verified Sprint 27 input SHA256 201d9b892f20e5a3b0ccd52f0cff017baf7baa4c2ac91a5beace1fd7cd982b41. Two arms, 16 AdamW updates each, lr .0007, seed 3030 and replay seed 3031; 640 supervised target tokens per arm, mixed raw/colon-separated decimal inputs, copying curriculum and previous-task rehearsal. Identical example sampling, not compute matched. Expand FFN 160 -> 1664 with Sprint 27 widening; 4 layers, width 64, 8 experts top-2, context 48. Independent parameters 1046592 -> 10287168. Maximum initial logit difference 0 on the fixed random probe. Both checkpoints saved and reloaded with matching outputs. Local unit tests 85/85 passed.

| Metric | Base | Control | Expanded |
|---|---:|---:|---:|
| Prior exact /90 | 78 | 77 | 74 |
| Raw fresh exact /64 | 0 | 0 | 0 |
| Marked fresh exact /64 | 0 | 0 | 0 |
| zh retention loss | .900573 | .924544 | .867799 |
| en retention loss | 1.907645 | 1.829145 | 1.843187 |
| code retention loss | 1.050210 | .967248 | .941273 |

16 fresh unordered pairs excluding Sprint 25/27/28/29 holdouts, both orders and both operators and two formats. Correlated queries, not 128 independent pairs. One seed, short training, reused old task dev set, synthetic template retention. No candidate promoted; expansion is not evidence of improved intelligence. No learned decimal position embeddings, 3B training or 256K validation. The large expert width is an experimental architecture, not a recommended production balance.

Reproduce: python train30.py --checkpoint PATH_TO_SPRINT27_WIDENED --out outputs/sprint30 --steps 16

Control SHA256: 0db70dfd1358589dc92d38e3f5809235d684a84a7a22019fed95033bb3a4b681
Expanded SHA256: 7b4e7a8e11b4b6c651df79967209b48536dbf9c51109838b784b8084aadbc99e

Weights not committed. Next: improve supervision volume and held-out task performance before further parameter scaling.
