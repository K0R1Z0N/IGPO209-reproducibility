#!/usr/bin/env bash
# Full pipeline from the raw CICIoT2023 CSV files (place them in data/raw/CICIoT2023/).
set -e
PY="${PY:-python}"
"$PY" prepare/prepare_ciciot2023.py --config prepare/ciciot2023.yaml
"$PY" prepare/native_counts.py --config prepare/ciciot2023.yaml results_new/native_counts.json
"$PY" run_protocols.py data/processed/ciciot2023_sample.parquet results_new
"$PY" run_shortcut.py data/processed/ciciot2023_sample.parquet results_new
"$PY" analyze.py results_new/raw_results.csv results_new
