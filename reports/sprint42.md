# Sprint 42 — corpus-derived vocabulary growth and checkpoint recovery

Sprint 40 102M weights still unavailable in the current runtime. Verified Sprint 41 fallback full checkpoint SHA256 88ecdc5af49958eacfca3e146cb17200d555a9804f84bb32e1480ab9f9f49305. Append ASCII BPE merges using indexed weighted pair counts, frequency >=2, target 4096 but corpus exhausted at 3462 tokens (no padding). Preserve existing Unicode character list. Remap old embedding rows and initialize new BPE rows by constituent mean, retain AdamW moments and parameter step, zero new moment rows. Fixed old-ID mapped logit max error 0, not softmax equivalence. Actual params 10488768, context 1024. Four updates, 4096 targets, inherited optimizer, two CPU threads. Train on nine local CPython source modules, 103 full windows; 12 fixed 256-character snippets from fractions/calendar/difflib, earlier development modules, not a new final holdout. Exact source hashes in local results.json. No public weight upload.

| Metric | Base | Migrated | Trained |
|---|---:|---:|---:|
| Canonical token NLL bits per UTF-8 byte (no EOS) | 5.677686 | 5.380565 | 5.263212 |
| Tokens over same 3072 bytes | 3072 | 1314 | 1314 |

3/3 new local tests passed (not complete historical suite). Saved model reload verified with finite logits, tied embedding and nonempty optimizer. Full checkpoint 126066381 bytes, SHA256 eb273b070094d90835ad0677daa87c37c54db3e18c59fc5d29aae0da9a8d5efd. Independent weights-only backup 42042263 bytes, SHA256 be1ac90ab783ca115d2c0459df251bec4572745d65608b0afabb57d9a6c3360e; does not preserve optimizer. Both delivered privately, not committed. This is not a durable external backup until user saves it. Checkpoint schema vocab42 needs explicit continuation support; resume41 rejects unknown optimizer formats. No 102M recovery, no Chinese vocabulary improvement, no matched control, single seed, small dev set, no general coding or 256K effective context claim. Review applicable source license and notices before distribution.

Reproduce: python vocab42.py --checkpoint PATH_TO_SPRINT41 --expected-sha 88ecdc5af49958eacfca3e146cb17200d555a9804f84bb32e1480ab9f9f49305 --out outputs/s42 --steps 4 --size 4096
