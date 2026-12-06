#!/usr/bin/env bash
set -euo pipefail
umask 077
export OLLAMA_HOST=127.0.0.1:11435
export OLLAMA_MODELS="$PWD/.agentcore/ollama-models"
export OLLAMA_NO_CLOUD=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1
case "${1:-}" in
  serve)
    mkdir -p "$OLLAMA_MODELS"
    exec ollama serve
    ;;
  pull)
    exec ollama pull qwen3:4b-instruct
    ;;
  list)
    exec ollama list
    ;;
  *)
    printf 'Usage: bash scripts/local_ollama.sh serve|pull|list\n' >&2
    exit 2
    ;;
esac
