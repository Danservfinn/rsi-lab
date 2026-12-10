#!/usr/bin/env bash
# Download Qwen3.5 Base checkpoints (Apache-2.0) and convert them to 4-bit MLX.
# Usage: scripts/convert_models.sh [0.8b|4b|all]
set -euo pipefail
cd "$(dirname "$0")/.."
which="${1:-all}"

convert() {
  local size="$1"
  local hf="Qwen/Qwen3.5-${size/b/B}-Base"
  local out="models/qwen3.5-${size}-base-4bit"
  if [[ -f "$out/config.json" ]]; then echo "exists: $out"; return; fi
  echo "converting $hf -> $out"
  uv run mlx_lm.convert --hf-path "$hf" --mlx-path "$out" -q --q-bits 4 --q-group-size 64
}

case "$which" in
  0.8b) convert 0.8b ;;
  4b) convert 4b ;;
  all) convert 0.8b; convert 4b ;;
  *) echo "unknown: $which" >&2; exit 64 ;;
esac
