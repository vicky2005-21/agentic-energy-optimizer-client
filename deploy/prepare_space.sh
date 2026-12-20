#!/usr/bin/env bash
# Assemble deploy/space_build/: only what the dashboard needs, plus the Space files.
#   bash deploy/prepare_space.sh
# The raw 127 MB UCI file, the venv, tests, reports and model_features.csv are left out;
# the dashboard reads only the processed dataset, the models and the outputs.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/deploy/space_build"

rm -rf "$OUT"
mkdir -p "$OUT/data/processed"
cp -R "$ROOT/src" "$ROOT/dashboard" "$ROOT/models" "$ROOT/outputs" "$ROOT/.streamlit" "$OUT/"
cp "$ROOT/data/processed/final_energy_process_dataset.csv" "$ROOT/data/processed/feature_columns.json" \
   "$ROOT/data/processed/market_signals_germany.csv" "$OUT/data/processed/"
cp -R "$ROOT/data/samples" "$OUT/data/"
cp "$ROOT/deploy/Dockerfile" "$ROOT/deploy/requirements.txt" "$ROOT/deploy/.dockerignore" "$OUT/"
cp "$ROOT/deploy/space_README.md" "$OUT/README.md"
find "$OUT" \( -name "__pycache__" -o -name ".DS_Store" \) -prune -exec rm -rf {} +

echo "Space files ready in $OUT ($(du -sh "$OUT" | cut -f1))"
