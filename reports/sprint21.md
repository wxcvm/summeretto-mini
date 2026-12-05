# Sprint 21 — persistent temporal memory

SQLite exact-key memory. Each key/source history advances monotonically; a newer revision truncates any overlapping previous interval. Times are nonnegative integer UTC epoch seconds; intervals are [start, stop). Latest exact duplicate is idempotent. Revisions use an immediate transaction. Cross-source disagreement yields conflict rather than selecting a winner. Parameterized SQL. No neural training.

Local PyTorch 2.10.0+cpu, OMP/MKL threads 2: 55/55 tests passed (6 new). Synthetic interval-oracle probe: three seeds 2101/2102/2103, 1440 revisions, 4080 queries after database reopen. All 4080 status/value and evidence sets matched the oracle (1575 found, 808 missing, 1697 conflict).

Reproduce:
- python -m unittest discover -s tests
- python probe21.py --out outputs/sprint21.json

Limitations: synthetic specification checks, not semantic language-model accuracy. Source labels are unverified. Reopening a database was tested, not process-kill crash recovery or concurrency stress. No encrypted storage, user isolation, authentication, full historical replay idempotence, or model integration. A later revision supersedes earlier ones even after the later revision expires. No parameter updates or claims of 3B/256K capability. Keep databases local and do not commit personal memories.
