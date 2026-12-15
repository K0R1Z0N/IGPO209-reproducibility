"""Count every label and family in the full CICIoT2023 CSV files (original class proportions,
used by analyze.py to reweight P-V accuracy and held-out recall).

usage: python prepare/native_counts.py --config prepare/ciciot2023.yaml results/native_counts.json
"""
import argparse, glob, json, os, sys

import polars as pl
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cascade.families import ciciot2023_family  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="prepare/ciciot2023.yaml")
ap.add_argument("out")
args = ap.parse_args()
cfg = yaml.safe_load(open(args.config))
files = sorted(glob.glob(os.path.join(cfg["raw_dir"], "**", "*.csv"), recursive=True))
lf = pl.concat([pl.scan_csv(f, infer_schema_length=10000) for f in files], how="vertical_relaxed")
lab = next(c for c in lf.collect_schema().names() if c.strip().lower() == cfg["label_column"].lower())
counts = lf.group_by(lab).len().collect(engine="streaming")
labels = {r[lab]: r["len"] for r in counts.iter_rows(named=True) if r[lab] is not None}
fams = {}
for k, v in labels.items():
    fams[ciciot2023_family(k)] = fams.get(ciciot2023_family(k), 0) + v
out = {"total_labelled": sum(labels.values()),
       "null_label_rows": sum(r["len"] for r in counts.iter_rows(named=True) if r[lab] is None),
       "families": fams, "labels": labels}
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(out, open(args.out, "w"), indent=1)
print(f"{out['total_labelled']:,} labelled rows, {len(labels)} labels -> {args.out}")
