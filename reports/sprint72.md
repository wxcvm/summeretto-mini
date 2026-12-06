# Sprint 72 — bounded multi-turn runtime and provenance checks

Added runtime72.py over runtime71.py. Check the configured model ID in /v1/models and require the same ID in completion metadata. This is an alias consistency check, not remote attestation of loaded model weights. Optional local GGUF magic and expected SHA256 check; the expected digest must come from a trusted publisher, and this does not prove the server actually loaded that file. Bounded conversation history (default 16000 characters, not tokens), explicit reset, transactional append only after a successful bounded answer. No silent history truncation. Retain loopback-only HTTP, no proxy/redirect, exact arithmetic routing, and source labels. CLI defaults to model-only, optional --tools.

Actual local validation: five new unittest cases passed in 1.596 seconds, including mock HTTP history delivery, wrong-model rejection, history preservation on failure, benchmark source separation and fixture hash validation. Mock responses are not model inference. Eight independent arithmetic smoke prompts: --tools returned 8/8 exact calculator answers; model-only attempt at port 18071 returned connection refused for all eight cases (exit 1). No real neural responses, no neural accuracy measurement. Not a broad benchmark. No GGUF/llama-server installed or cached here; Hugging Face name lookup yielded no address. Sprint70 checkpoint bytes unavailable; prior reports only. No new training, parameter increase, or context extension. Retain scratch-model branch and open-weight runtime separately.

Run with an already running local llama-server (alias summeretto-qwen, port 18071):
    python runtime72.py --benchmark
    python runtime72.py --tools --benchmark
    python runtime72.py --tools
    python -m unittest discover -s tests -p test_runtime72.py -v

Use /reset in the interactive CLI. Supply --gguf PATH --sha256 TRUSTED_SHA256 together to verify a local file. Strict response ID matching may need an explicit server alias; character budget is not a guarantee of fitting the actual context window. No release promotion.
