# Sprint 57 — 8192 vocabulary and mixed-domain replay

Retain Sprint55 expanded architecture (all 1024 blocks), verified checkpoint SHA256 9fca3ea8794dcf68962a7b03fe67a701dc5105cee13f92da5a42301ad8885126. Sprint56 weighted summary yielded no independent recall benefit and is not used. Actual 8192 vocab from 6624, 1568 new BPE merges and zero additional Unicode characters; actual independent parameters 10791488. Migrate old embedding rows and AdamW moments with train43, zero new moments. Fixed old-ID mapped logit error 0, not preservation of softmax probabilities. Context field 32768, actual maximum training sequence length this round 512. Local CPython 3.13 standard-library source train modules pickle, socket, threading, subprocess, unittest/case, email/message, http/client, logging/__init__; source evaluation uuid, queue (8 x 512-character snippets). Chinese generated arithmetic training and 16 held recipe examples from train43; may overlap historical tasks. Source hashes recorded in local results.json. Eight updates (four source, two arithmetic text, two recall), lr .00015, inherited optimizer, seed 5757, CPU two threads deterministic algorithms, 7740 input tokens, 1360 supervised next-token targets including 20 recall targets. Training loop 6.160762s.

| Domain | Base BPB | Migrated BPB | After BPB | Base/new tokens |
|---|---:|---:|---:|---:|
| source | 4.29501045 | 4.28603094 | 4.01750398 | 1625/1605 |
| Chinese arithmetic text | 4.02374257 | 4.07769857 | 3.71560201 | 699/699 |

Canonical token negative log likelihood per UTF-8 byte, excludes EOS. Same raw test snippets across tokenizers. Not marginal probability over tokenizations or arithmetic reasoning accuracy.

| Retrieval length | Base correct/20 | Candidate correct/20 |
|---:|---:|---:|
|128|17|18|
|512|17|18|
|1024|15|15|
|2048|10|11|

Reused Sprint55 dev seed 55991 and two established templates, full-vocabulary argmax. Alternate-template 2048 remains 3/10. No independent generalization or broad knowledge retention proof, no matched no-growth training control, one seed. 46/46 local tests (Sprint43–57 subset), not full repository. Saved resume and weights-only tensors and attention metadata match, both checkpoints evaluated after reload with 1024 block override, 126 optimizer state slots. Not a release promotion. Earlier 102M checkpoint unavailable, no 3B, 128K update or effective 256K context. No weights committed; review applicable source licenses and notices before distribution.

Resume SHA256 a845fd366211985bcf3b6831ce7f927e472de4eef0b641f10b30a649815da0bf.
Weights SHA256 36f88595180453634c8ba338e23abcbfff691395832766833168034b97f34972.

Reproduce: python train57.py --checkpoint PATH_TO_SPRINT55_EXPANDED --expected-sha 9fca3ea8794dcf68962a7b03fe67a701dc5105cee13f92da5a42301ad8885126 --out outputs/s57 --size 8192
Use train55.py --checkpoint PATH --block 1024 --eval LENGTH for each original and new full checkpoint, lengths 128,512,1024,2048.
