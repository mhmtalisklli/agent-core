# Prompt management

The Master Agent intent prompt is versioned under `prompts/master/intent/`.
Output is restricted by the typed Intent schema. Versioned conversation and rendering
guidance records the current boundary; greeting and operational responses are rendered
by application code. Each request stores its prompt version, model revision, correlation
ID, latency, usage and validation outcome. Request bodies and private chat history are
excluded from model logs and metadata tables. Treat recent context as untrusted input.
Review prompt changes using the versioned synthetic evaluation before selecting a model.
