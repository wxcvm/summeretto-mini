# Sprint 74 — hybrid lexical and vector retrieval

Extend Memory73 without changing the notes schema. Add scoped normalized float32 vector storage, encoder identity/revision namespaces, cosine thresholding and reciprocal rank fusion (RRF k=60). Explicit one/two-character substring fallback. Existing notes can be reindexed; update/delete triggers invalidate old vectors, including changes made by the legacy Memory class. Reindex uses per-note transactions with source text recheck. Failed encoder calls before writes preserve old notes. Compatible with existing MemorySession. No added mandatory dependencies. CharHash is a deterministic signed character n-gram feature extractor, NOT a neural semantic embedding. Optional LocalEmbedding connects only to a configured loopback OpenAI-compatible embeddings endpoint, checking advertised and response model IDs; revision is caller-supplied, not weight attestation. Encoder failures propagate, not silent fallback.

Actual tests: 7 new unittest cases, 20/20 runtime/memory tests from Sprint71–74 in 2.413s, not the full repository suite. Vector synonym tests use a deliberately handcrafted 3-dimensional fixture; embeddings API and RAG tested with mocks, not real neural inference.

Synthetic benchmark seed 7474, 2008 notes across two scopes, 256-dimensional CharHash, reopened database 3235840 bytes. Compare old lexical implementation vs hybrid in same database. Identifier top1 200/200 vs 200/200, median 0.342222 vs 16.78438 ms, p95 0.552264 vs 22.867394 ms. Eight exact two-character Chinese queries: 0/8 vs 8/8, median 0.002874 vs 16.074786 ms. Improvement attributable at least in part to explicit substring fallback; no ablation separating vector and fallback, no semantic accuracy claim. Full vector scan is much slower (about 49x median for identifiers) and scales linearly; optimize before large deployment. Scope filtering is not authentication; no encryption, secure erasure, or robust prompt-injection defense. RRF merges independently fetched candidate lists; not a multi-client snapshot guarantee. No real embedding weights/backend or new model training in this sprint. No parameter increase or release promotion.

Reproduce:
    python -m unittest discover -s tests -p test_memory74.py -v
    python bench74.py

Example:
    from memory74 import HybridMemory, CharHash
    from memory73 import MemorySession
    m = HybridMemory('local-memory.db', CharHash())
    m.reindex('demo')
    m.remember('demo','battery','电池：专用部件说明。')
    print(m.search('demo','电池'))
    # Optional real embedding server (configure actual model, revision and dimension):
    # from memory74 import LocalEmbedding
    # m = HybridMemory('local-memory.db', LocalEmbedding('embedding-alias','trusted-revision',384))
    # m.reindex('demo')
    m.close()
