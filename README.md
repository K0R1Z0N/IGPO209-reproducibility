IGPO209 - reproducibility package
"Zero-day promises and performance evidence: does the evaluation protocol change the verdict?"
B. E. Hadoui and M. Moughit, CIMPO 2026.

Contents
  run_protocols.py   P-V, P-Z (PREUVE-ZD) and P-L protocols; protocol fixed before the first run
                     (see its docstring): 4 detectors, seeds 0-2, splits 60/15/25, alpha 2%, 1%, 0.1%.
  analyze.py         tables, figures, Wilcoxon and Kendall tests from results/raw_results.csv.
  results/           raw results of the three runs (one row per seed x model x protocol x family x alpha),
                     the IAT/TTL sensitivity run (raw_results_allfeat.csv), summary.json and run logs.
  prepare/           script that builds the stratified CICIoT2023 sample from the public CSV files
                     (prepare_ciciot2023.py, its configuration and the family mapping).
  requirements-lock.txt  package versions used.

Data
  CICIoT2023 is not redistributed. Download it from the Canadian Institute for Cybersecurity
  (https://www.unb.ca/cic/datasets/iotdataset-2023.html) and cite Neto et al. (2023), Sensors, 23(13), 5941.

Steps
  1. python prepare/prepare_ciciot2023.py --config prepare/ciciot2023.yaml
     (paths in the configuration are relative to the folder holding data/raw/CICIoT2023;
      the script imports cascade.families from ../src - place prepare/cascade under src/ or on PYTHONPATH)
  2. python run_protocols.py data/processed/ciciot2023_sample.parquet results_new
  3. python analyze.py results_new/raw_results.csv results_new

SHA-256 checksums of all files are listed in SHA256SUMS.txt.
