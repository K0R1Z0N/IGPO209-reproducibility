"""Stream the CICIoT2023 CSVs and write a per-label stratified sample to parquet.

The full dataset (~46M rows) does not fit in 16 GB RAM; we cap every raw label
and keep a large benign share (needed by the normality models).

usage: python scripts/prepare_ciciot2023.py --config configs/ciciot2023.yaml
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import polars as pl
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cascade.families import BENIGN, ciciot2023_family  # noqa: E402


def collect(lf: pl.LazyFrame) -> pl.DataFrame:
    try:
        return lf.collect(engine="streaming")
    except TypeError:                       # older polars
        return lf.collect(streaming=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/ciciot2023.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    lab = cfg["label_column"]
    files = sorted(glob.glob(os.path.join(cfg["raw_dir"], "**", "*.csv"), recursive=True))
    if not files:
        sys.exit(f"No CSV files under {cfg['raw_dir']} - see README 'Get the data'.")
    print(f"{len(files)} CSV files")

    lf = pl.concat([pl.scan_csv(f, infer_schema_length=10000) for f in files], how="vertical_relaxed")
    # MERGED_CSV uses 'Label', the per-attack CSVs use 'label': match case-insensitively
    cols = lf.collect_schema().names()
    match = [c for c in cols if c.strip().lower() == lab.lower()]
    if not match:
        sys.exit(f"No '{lab}' column found. Columns: {cols}")
    lab = match[0]
    # a few rows in the official files are truncated (no label, empty features): drop them
    n_bad = collect(lf.filter(pl.col(lab).is_null()).select(pl.len())).item()
    print(f"dropping {n_bad} truncated rows with no label")
    lf = lf.filter(pl.col(lab).is_not_null())
    counts = collect(lf.group_by(lab).len())
    s = cfg["sampling"]
    frac = {}
    for row in counts.iter_rows(named=True):
        cap = s["max_benign"] if ciciot2023_family(row[lab]) == BENIGN else s["max_per_attack_label"]
        frac[row[lab]] = min(1.0, cap / row["len"])
        print(f"  {row[lab]:<28} {row['len']:>10,}  keep {frac[row[lab]]:.4f}")

    M = 1_000_000_000
    sample = collect(
        lf.with_row_index("_i")
          .filter((pl.col("_i").hash(s["seed"]) % M).cast(pl.Float64)
                  < pl.col(lab).replace_strict(frac, default=0.0, return_dtype=pl.Float64) * M)
          .drop("_i"))
    sample = sample.rename({lab: "label"}).with_columns(
        pl.col("label").map_elements(ciciot2023_family, return_dtype=pl.String).alias("family"))
    os.makedirs(os.path.dirname(cfg["processed_file"]), exist_ok=True)
    sample.write_parquet(cfg["processed_file"])
    print(f"wrote {len(sample):,} rows -> {cfg['processed_file']}")
    print(sample.group_by("family").len().sort("len", descending=True))


if __name__ == "__main__":
    main()
