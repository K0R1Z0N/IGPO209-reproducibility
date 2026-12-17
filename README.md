# IGPO209 - reproducibility package

*Zero-day promises and performance evidence: does the evaluation protocol change the verdict?*
B. E. Hadoui, M. Moughit and R. Hadia, CIMPO 2026.

## Contents
- `run_protocols.py`: P-V, P-Z (PREUVE-ZD) and P-L protocols, fixed before the first run (see its docstring):
  four detectors, seeds 0-2, splits 60/15/25, target false-alarm rates 2%, 1% and 0.1%.
- `run_shortcut.py`: sensitivity check with IAT and Time_To_Live reinstated (amendment A1).
- `analyze.py`: tables, figures, Wilcoxon and Kendall tests.
- `prepare/`: builds the stratified sample from the CICIoT2023 CSV files (`prepare_ciciot2023.py`)
  and counts the original class proportions (`native_counts.py`); `src/cascade/families.py` maps labels to families.
- `results/`: the files that produced the article: raw results of the three runs (one row per
  seed x model x protocol x family x alpha), the sensitivity run, `summary.json` and run logs.
- `reproduce.sh`: the whole pipeline. `requirements-lock.txt`: package versions used.

## Data
CICIoT2023 is not redistributed. Download the CSV files from the Canadian Institute for Cybersecurity
(https://www.unb.ca/cic/datasets/iotdataset-2023.html) into `data/raw/CICIoT2023/` and cite
Neto et al. (2023), *Sensors*, 23(13), 5941.

## Reproduce
```
pip install -r requirements-lock.txt
PY=python bash reproduce.sh      # writes data/processed/ and results_new/
```
A rerun from the raw files on 2026-12-15 with these package versions reproduced `results/` exactly:
the same sample (1,407,679 rows), all 432 rows of `raw_results.csv`, all 75 rows of
`raw_results_allfeat.csv`, `native_counts.json`, `duplicates.json` and all 327 numeric values of
`summary.json`. The sampling uses a polars row hash, so other polars versions may draw a different sample.

SHA-256 checksums of all files are listed in `SHA256SUMS.txt`.
