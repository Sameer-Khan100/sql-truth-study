#!/usr/bin/env bash
# Rebuild everything: data, split, queries of both models, judging, tables and figures.
# Four to five hours on an Apple M2 Pro, almost all of it writing queries.
# Finished questions are skipped, so an interrupted run continues where it stopped.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=src

python -m sql_truth download
python -m sql_truth split
for model in 3b 1.5b; do
  for release in 2025 2026; do
    python -m sql_truth generate --model "$model" --release "$release"
    python -m sql_truth judge --model "$model" --release "$release"
  done
done
python -m sql_truth report
