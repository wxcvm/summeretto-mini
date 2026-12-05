# Sprint 23 — bounded Chinese query interface

Explicit aliases and full-match query templates over TemporalMemory. NFKC/casefold normalization, collision-aware alias lookup, ambiguity and unsupported-query handling, and deterministic Chinese rendering. Query time is supplied separately. No neural training, no weight changes.

Local unittest: 65/65 passed (6 new), 1.618s. Generated grammar integration probe: seeds 2301/2302/2303, 864 cases. Status/value and evidence correct in every case: found 432/432, conflict 48/48, expired/missing 96/96, unknown alias 96/96, ambiguous 96/96, unsupported 96/96.

Reproduce: python probe23.py --out outputs23.json ; python -m unittest discover -s tests

Limitations: synthetic closed grammar tests, not natural language understanding or independently sampled paraphrases. Requires explicitly registered aliases, exact normalization and caller-supplied time. No semantic matching, source verification, language generation, multi-turn disambiguation or model integration beyond the existing memory interface. No 3B or 256K capability demonstrated. Keep default deterministic.
