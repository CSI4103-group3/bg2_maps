#!/usr/bin/env bash
# Format all project JSON files with prettier (matches the editor's format-on-save).
# Run after regenerating maps/corpus.json or maps/AREAS.md inputs, or just let
# your editor handle it when you save a file by hand.
set -euo pipefail
cd "$(dirname "$0")/.."
prettier --write "maps/*.json" "maps/*/*.json" "examples/**/*.json"
