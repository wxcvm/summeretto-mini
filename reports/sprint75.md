# Sprint 75 — bounded NumPy cache, 100k-note scale test

FastMemory extends HybridMemory with exact vector scanning using NumPy float64 accumulation over stored float32 rows. Single-scope matrix cache defaults to 64 MiB and max 100000 cached rows, plus metadata and temporary arrays (not a total-process RAM limit). Over-budget scopes use chunked scanning, 2048 rows by default. Only candidate rows near or above the top-k cutoff are rescored in legacy Python summation order; 1e-10 margin assumes normalized rows. Initial vectorized implementation had some top-4 ordering differences; rescoring resolved all measured differences. Cache invalidated using SQLite PRAGMA data_version and total_changes; never populate cache inside an active transaction. Retry once on detected concurrent modifications during vector retrieval; lexical and vector results are not an atomic cross-client snapshot. Cache is in-process, no ANN index, still O(Nd), write-heavy or scope-switching workloads may be slow. Scope filtering is not authentication, no encryption or secure erasure.

27/27 local runtime/memory tests (Sprint71–75, seven new), not entire historical repository. NumPy 2.3.5, OPENBLAS_NUM_THREADS=1. New optional module requires NumPy; older memory modules unchanged.

## Matched 2008-note experiment (seed 7474)

1008 notes in queried scope, 200 synthetic exact identifier queries and eight two-character Chinese keywords, top-4 results. 200/200 and 8/8 top-1 for old, cached and streamed modes; all 208 top-4 rankings identical in final run.

| Mode | Identifier median ms | p95 ms |
|---|---:|---:|
| Sprint74 original | 15.764213 | 17.651726 |
| Sprint75 streamed | 4.2943605 | 5.053866 |
| Sprint75 warm cache | 0.8255845 | 1.123437 |

Warm cache median 19.1x faster vs old. First cold query 19.681559 ms, matrix 1032192 bytes, 208 cache hits, one build. DB 3239936 bytes.

## Actual 100000-note experiment (seed 7576)

50k notes in each of two scopes, 256-dimensional CharHash, 20 queries in scope a, reopened DB. Insert and index in batch transaction 14.237386 s, DB 158134272 bytes, matrix 51200000 bytes. Cold query 548.106105 ms. Warm median 9.690041 ms (p95 13.214469); streamed median 295.3500885 ms (p95 335.033447). Both 20/20 top-1 and identical top-4 rankings. Not compared with old Python scan at this size. Cache 30.5x faster than streamed. Synthetic identifier lookup, not semantic retrieval, long-context reasoning, model answers, or proof of arbitrary workload performance. DB was temporary; benchmark rebuilds it. No real embedding/model backend, no new neural training, no parameter increase. Prior 103.72M model milestone is historical, not newly validated. No release promotion.

Reproduce with Python and NumPy installed:
    python -m unittest discover -s tests -p test_memory75.py -v
    python bench75.py
    python bench75.py --large
