# Sprint 22 — grounded response integration

Existing Sprint 12 aux=0.05 MoE checkpoint (189248 parameters, original context 48), SHA256 686d86c003a54a46bf3a386b601d08e31d57e2a72352b75954a9bc48bba3ae4d. PyTorch 2.10.0+cpu, 2 threads. No training or weight changes.

TemporalMemory supplies exact-key status, value and evidence. For found records the optional LM scores two fixed presentation templates by conditional mean log probability. It cannot change the returned value or evidence. Missing and conflict bypass the LM. Over-budget and nonfinite style scores fall back to deterministic formatting.

Three synthetic seeds (2201,2202,2203), 96 cases after reopening databases. Found 48/48, missing 24/24, conflict 24/24; all 96 status/value, evidence and rendered text checks pass. All 48 found cases ran style selection; all selected Recorded, no fallbacks. Local unit tests 59/59 (4 new).

Reproduce: python probe22.py --checkpoint PATH --out outputs/sprint22.json (trusted local Sprint 12 checkpoint required). python -m unittest discover -s tests

The LM provides no demonstrated benefit over deterministic formatting; it is optional and should remain off by default. Structured exact-key queries only, no semantic parsing or free-form generation. Evidence labels are not verified independently. Synthetic tests establish integration behavior, not neural knowledge or general accuracy. No 3B or 256K capability demonstrated.
