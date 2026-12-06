# Sprint 71 — open-weight runtime path (experimental)

The scratch-trained Summeretto model remains a separate research branch. An optional local OpenAI-compatible llama.cpp backend permits reuse of pretrained weights without claiming they were trained by Summeretto. Candidate upstreams: Qwen/Qwen3-0.6B (Apache-2.0, 32768 native context) and Qwen/Qwen2.5-0.5B-Instruct-GGUF (official GGUF repository). Review each model's license and preserve attribution before redistribution. No upstream weights copied or fine-tuned in this sprint.

## Windows / CPU quick start

Install llama.cpp from its official release and obtain the official file qwen2.5-0.5b-instruct-q4_k_m.gguf from https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/main . Verify the downloaded file against its published hash when available. Run in PowerShell:

    .\llama-server.exe -m .\qwen2.5-0.5b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 18071 --alias summeretto-qwen -c 4096 -ngl 0

Then run these from the repository with Python 3.10+:

    python runtime71.py "计算：26+74=" --port 18071
    python runtime71.py "你好，请介绍一下你自己。" --port 18071
    python runtime71.py "计算：26+74=" --port 18071 --model-only
    python -m unittest discover -s tests -p test_runtime71.py -v

The output includes text, source, model. Source is exact-addition-tool or local-backend; model is the backend's reported ID (or requested ID when absent), not proof of weight identity. The exact route accepts two nonnegative decimal integers of at most nine digits and only the two complete prompt patterns; unsupported expressions are sent to the local backend. Model-only bypasses the calculator. No eval, no external API keys, no environment proxy, no redirect following, loopback only. This is single-turn inference, not a chat-history or LoRA trainer.

## Actual validation

- 3/3 new local unittest cases passed in 0.091 s. Exhaustive two-digit ordered pairs 10..99 x 10..99 x 2 templates: 16200/16200 calculator answers correct; not neural arithmetic or a comparable model benchmark.
- Real loopback HTTP transport tested against a mock server: routing, request payload, model-only bypass, provenance, no redirects. Not real llama.cpp/Qwen inference.
- Current environment has no cached upstream weights and no llama.cpp/Transformers runtime; DNS resolution of huggingface.co failed. Real inference attempt on default port 8080 returned HTTP 404. No new model training or upstream benchmark.
- Sprint70 large checkpoint unavailable in current filesystem; latest accessible weights-only file found was Sprint65, SHA256 50eb73e9bed62b6ffd4d7ca3248c321e4185b8a2a552c87a0756ba5567db9706 (matched historical report). No Sprint65 optimizer checkpoint in its directory. Do not silently treat an older checkpoint as Sprint70 or claim resumed training.
- Preserve 103.72M Sprint70 reported milestone, no parameter increase or effective 256K claim. Next: real upstream benchmark in local environment, then licensed LoRA experimentation with provenance.

Sources: https://huggingface.co/Qwen/Qwen3-0.6B ; https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF ; https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md .
