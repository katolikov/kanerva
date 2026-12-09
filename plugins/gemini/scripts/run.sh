#!/bin/sh
# Runs the bundled kanerva package. uv supplies NumPy when it is available.
ROOT="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
export PYTHONPATH="$ROOT/lib${PYTHONPATH:+:$PYTHONPATH}"
export KANERVA_PROJECT_DIR="${KANERVA_PROJECT_DIR:-${CLAUDE_PROJECT_DIR:-${DEVIN_PROJECT_DIR:-$PWD}}}"

# Run from the plugin folder, so that a project's own modules and .python-version stay out of the way.
cd "$ROOT" || exit 0

run() {
  if command -v uv >/dev/null 2>&1; then
    onnx="--with onnxruntime>=1.18 --with tokenizers>=0.19"
    case "$KANERVA_EMBEDDER" in
      static) extras="--with model2vec>=0.6" ;;
      off) extras="" ;;
      minilm|multilingual) extras="$onnx" ;;
      # The first hook must not wait for packages: a background download brings them with the model.
      *) if [ -f "${KANERVA_HOME:-$HOME/.kanerva}/models/all-MiniLM-L6-v2/onnx/model.onnx" ]; then extras="$onnx"; else extras=""; fi ;;
    esac
    # Offline first: with the packages cached, memory must not wait on a network that may not answer.
    # Python removes the marker as it starts. One that is still there means uv could not start Python offline, and only
    # then is the command run again with the network: a command that ran and failed is not run twice.
    marker=$(mktemp "${TMPDIR:-/tmp}/kanerva.XXXXXX" 2>/dev/null) || marker=""
    exec 4>&1
    # shellcheck disable=SC2086
    errors=$(KANERVA_STARTING="$marker" uv run --quiet --offline --no-project --with 'numpy>=1.26' $extras python -m kanerva "$@" 2>&1 >&4)
    code=$?
    exec 4>&-
    if [ "$code" -eq 0 ] || { [ -n "$marker" ] && [ ! -e "$marker" ]; }; then
      [ -z "$marker" ] || [ ! -e "$marker" ] || rm -f "$marker"
      [ -z "$errors" ] || printf '%s\n' "$errors" >&2
      return "$code"
    fi
    [ -z "$marker" ] || rm -f "$marker"
    # shellcheck disable=SC2086
    uv run --quiet --no-project --with 'numpy>=1.26' $extras python -m kanerva "$@"
  elif command -v python3 >/dev/null 2>&1; then
    python3 -m kanerva "$@"
  else
    python -m kanerva "$@"  # where the interpreter has no other name, as on Windows
  fi
}

case "$1" in
  hook|hook-host)
    # A memory failure must never block the agent.
    run "$@" 2>/dev/null || true
    exit 0
    ;;
esac
run "$@"
