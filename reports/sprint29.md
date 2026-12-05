# Sprint 29 — digit separation and copying curriculum

Base: Sprint 27 widened, SHA256 201d9b892f20e5a3b0ccd52f0cff017baf7baa4c2ac91a5beace1fd7cd982b41. 1,046,592 independent parameters, context 48. Two arms, 48 AdamW updates each at lr .001, seed 2929, language replay seed 2930. Each arm uses 1536 supervised answer tokens. First quarter: two-digit copying plus old single-digit rehearsal; remaining steps mix copying and comparison. Compare raw decimal inputs against colon-separated digits, not learned positional embeddings. Same numeric sampling across arms.

| Metric | Base | Raw training | Marked training, marked inputs |
|---|---:|---:|---:|
| Fresh max exact /64 | 0 | 2 | 8 |
| Fresh min exact /64 | 0 | 3 | 12 |
| Prior exact /90 | 78 | 65 | 65 |
| zh loss | .900573 | .831796 | .814226 |
| en loss | 1.907645 | 1.662217 | 1.615810 |
| code loss | 1.050210 | .878585 | .825206 |

32 fresh unordered evaluation pairs, both orders and both operators, excluded earlier holdouts. Individual number values can recur across training and test. Marked candidate on raw inputs gets 0/128, so format transfer fails. Both candidates reload with matching logits. 83/83 local tests passed. No candidate promoted, no general mathematical reasoning or 3B/256K claim. One seed; correlated queries, synthetic templates; language retention loss is not general proficiency. Both arms use the same curriculum; this does not isolate curriculum benefit relative to no curriculum.

Reproduce: python train29.py --checkpoint PATH_TO_SPRINT27 --out outputs/sprint29 --steps 48

Raw candidate SHA256: 4e5cd971ad89133adb0427ccd1ab4ab593d831bfa5e9137d27b8b24286cdfaef
Marked candidate SHA256: df9cbfe04e6305e4fa2e05f98c587858c53b1cf21e1aa33d445780d07235d5ac
