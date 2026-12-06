# Sprint 77 — pinned real-model CPU benchmark

Shift from retrieval optimization to open-weight model validation. Official Qwen/Qwen2.5-0.5B-Instruct, Apache-2.0, pinned revision 7ae557604adf67be50417f59c2c2f167def9a775. Official 988 MB safetensors file SHA256 fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe, checked against the publisher's file page. Download only the named files and load locally with trust_remote_code=False and use_safetensors=True. CPU float32, deterministic greedy generation capped at 24 new tokens. Model weights not redistributed.

24 independent synthetic prompts: eight seeded two-digit arithmetic, eight fictional identifier questions without notes, eight same questions augmented by one retrieved note via FastMemory/CharHash. No calculator route or generated training labels. Strict exact answer after NFKC and whitespace stripping. This is a smoke suite, not a broad model benchmark. RAG questions test copying retrieved facts, not semantic reasoning. Record raw generations, retrieved keys, timing, measured parameter count, version and weight digest.

Actual local tests: 36/36 Sprint71–77 runtime/memory tests in 3.378s; four new benchmark tests. The fixture simulates extraction only to test harness logic; its scores are not model scores. Local DNS failed for Hugging Face, GitHub and PyPI; Transformers, FAISS, hnswlib and llama-server are unavailable. No verified model responses, new neural training or parameter increase in local environment. Sprint70 checkpoint bytes unavailable here. Prior model CI run 47665394031 completed successfully after the NumPy dependency fix.

Run bench77.py --out results/sprint77.json --threads 2 after installing CPU PyTorch, NumPy and Transformers. Optional --offline uses only cached files. A separate CPU workflow is intended to run the benchmark on the dev branch and retain JSON results; workflow results must be checked separately, no success assumed. No release promotion.

Sources:
https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775
https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/model.safetensors
