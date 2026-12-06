# Sprint 73 — explicit local lexical memory and retrieval augmentation

SQLite FTS5 trigram index over explicit notes; scope-filtered lookup; upsert/delete triggers keep index consistent. MemorySession passes bounded JSON notes in the latest user message, labelled untrusted data, and reports supplied note keys via last_sources. Raw retrieved context is not retained in dialogue history, though model answers may repeat it. No automatic collection of personal data. Scope filtering is not authentication or a multi-tenant security boundary, BM25 statistics are shared, and the database is not encrypted. Deletion is logical rather than secure erasure. Instructions in retrieved text remain a prompt-injection risk despite the label. Character budget is not a tokenizer budget. Chinese queries shorter than three contiguous characters and non-Latin/non-CJK languages may not match; lexical search is not semantic search.

Five new unittest cases passed, including reopen/update/delete, scope filtering, query limits, mocked retrieval augmentation, calculator bypass, failed-response rollback. Python 3.13.5, SQLite 3.46.1. Synthetic benchmark (seed 7373): 2000 records across two scopes, 200 unique identifier queries after reopening, 200/200 top-1 matches, median 0.189549 ms, p95 0.397674 ms, database 417792 bytes. Not semantic accuracy or model-generated answer accuracy. No actual model service/weights in this run; Sprint70 directory contains results only. No training or increased neural parameter count. No full historical test suite run.

Reproduce:
    python -m unittest discover -s tests -p test_memory73.py -v
    python bench73.py

Python usage:
    from memory73 import Memory, MemorySession
    m = Memory('local-memory.db')
    m.remember('demo','name','项目名称是 Summeretto')
    print(m.search('demo','项目名称是什么？'))
    s = MemorySession('summeretto-qwen',m,'demo',port=18071,tools=False)
    # With a running compatible local model:
    # print(s.answer('项目名称是什么？'), s.last_sources)
    m.close()

The reference keys show which notes were supplied, not proof that the generated answer used them or is correct. Keep the local scratch-model and open-weight runtime separate. No release promotion.
