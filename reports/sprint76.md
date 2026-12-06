# Sprint 76 — optional compressed vector shortlist

FAISS and hnswlib unavailable in local runtime; no claim of using either. SketchMemory extends FastMemory with seeded random sign projection (128 bits by default), packed Hamming-distance scan, deterministic cutoff ties, SQL candidate fetch and original exact cosine reranking within the shortlist. Still linear in number of signatures; not HNSW or a sublinear ANN index. Default shortlist=0 preserves exact search. Optional shortlist=256 or 1024 with cache_bytes=0 reduces resident array size. Sketch byte budget includes int64 IDs and packed signatures, excludes projection, temporary arrays, database and process overhead. Uses existing SQLite change stamps; active transactions, over-budget indexes and insufficient candidates fall back to exact scan. No global guarantee of exact top-k recall in approximate mode.

Actual local test: 32/32 Sprint71–76 runtime/memory tests, 5 new, 3.993s. NumPy 2.3.5, OPENBLAS_NUM_THREADS=1. Synthetic benchmark: 100000 notes, 50000 in queried scope, 40 identifier queries, seed 7676/7677, same CharHash256 vectors and DB for each mode. Build 13.808s, DB 158134272 bytes.

| Mode | Vector median ms | Recall@4 against exact | Identifier top1 | Resident index arrays bytes |
|---|---:|---:|---:|---:|
| Exact | 7.7397 | 1 | 40/40 | 51200000 |
| Sketch 256 | 12.0434 | 0.80625 | 40/40 | 1200000 |
| Sketch 1024 | 21.5473 | 0.90625 | 40/40 | 1200000 |

Cold ms 391.64, 329.26, 374.19 respectively. Both sketch hybrid modes 40/40 identifier top1; hybrid median 13.23 and 22.57ms. 256 arm had two fallback streamed scans across cold and timed vector/hybrid queries; 1024 arm none. Resident arrays reduced 97.65625%, not total RAM. Approximate slower and worse recall than exact; retain exact default. No million-note run, no trained embedding backend, no neural training or parameter increase. Benchmark is synthetic identifier lookup, not semantic accuracy. Temporary database rebuilt by benchmark.

Sprint75 CI run 47664595542 failed because NumPy missing (ModuleNotFoundError in test_memory75). Added pinned NumPy installation from PyPI in CI commit 6e0370f4bc5c5745a5b7d6040039d2c6a62ffa51; subsequent full CI result must be checked separately. No tests skipped.

Reproduce with Python 3.10+ and NumPy 2.3.5:
    python -m unittest discover -s tests -p test_memory76.py -v
    python bench76.py
