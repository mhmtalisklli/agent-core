# Local inference on macOS

Install Ollama with `brew install ollama`. Run `bash scripts/local_ollama.sh serve` in a
separate terminal and `bash scripts/local_ollama.sh pull` once. This binds an AgentCore-scoped
instance to `127.0.0.1:11435` with cloud features disabled, one parallel inference and model
files underneath ignored `.agentcore/`. Stop that foreground process with Ctrl-C. Other
Ollama instances and login items are outside this command.

The first candidate is [Qwen3 4B Instruct](https://ollama.com/library/qwen3%3A4b-instruct),
Apache-2.0, Q4_K_M and roughly 2.5 GB. Gemma 3 4B is a multilingual alternative with a larger
3.4 GB model file and Gemma terms. Llama 3.2 3B does not list Turkish among its officially
supported languages. The catalog caps runtime context at 4096 and model output at 256
tokens. Unified memory also carries the inference runtime and context cache. Measure
both the model process and system pressure rather than equating download size with RAM.

Apply the database migration using `uv run --locked python -m agentcore.local.cli setup`.
To opt in, put `AGENTCORE_MODEL_ENABLED=true` in a mode-0600 `.agentcore/model.env`
file and restart AgentCore once. Use `local.cli model status`, `local.cli doctor` and
`bash scripts/local_ollama.sh list` to verify the pinned digest and local availability.
Slash commands continue even when the dedicated model process is unavailable.
