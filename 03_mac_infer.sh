#!/usr/bin/env bash
# Stage 3, run on the Mac: ask the exported model one question about one image.
#
# Usage:
#   ./03_mac_infer.sh path/to/image.jpg "Question text with options"
#
# Needs the runs/gguf folder copied from the A10 (see README).
# Needs llama.cpp, which provides llama-mtmd-cli:  brew install llama.cpp
set -euo pipefail

GGUF_DIR="${GGUF_DIR:-runs/gguf}"
IMG="${1:?image path required}"
QUESTION="${2:?question text required}"

MODEL=$(find "$GGUF_DIR" -name '*.gguf' ! -name 'mmproj*' | head -1)
MMPROJ=$(find "$GGUF_DIR" -name 'mmproj*.gguf' | head -1)

if [[ -z "$MODEL" || -z "$MMPROJ" ]]; then
  echo "Model or mmproj file not found in $GGUF_DIR" >&2
  exit 1
fi

llama-mtmd-cli -m "$MODEL" --mmproj "$MMPROJ" --image "$IMG" -p "$QUESTION" --temp 0
