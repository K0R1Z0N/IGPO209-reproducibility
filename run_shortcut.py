"""Amendment A1 (2026-11-30, before the main results were analysed): a typical vendor dossier keeps
every feature. Re-run P-V and P-Z WITH IAT and Time_To_Live (suspected capture shortcuts), same
splits/seeds/models as run_protocols.py. RF is skipped under P-Z for compute time (documented).
Output: results/raw_results_allfeat.csv (feature_set = 'all')."""
import sys, time
from pathlib import Path
import numpy as np, polars as pl
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2]]
src = open(Path(__file__).with_name("run_protocols.py"), encoding="utf-8").read()
head = src.split("rows = []")[0].replace('"IAT", "Time_To_Live"', "")   # keep every feature
exec(head)
log("AMENDMENT A1 all features:", len(FEATS), FEATS[-6:])
rows = []
def add(**k): rows.append(dict(feature_set="all", **k))
for seed in SEEDS:
    part = split_idx(seed); ben = fam == "Benign"; tr, va, te = part == 0, part == 1, part == 2
    mu = X_all[ben & tr].mean(0); sd = X_all[ben & tr].std(0) + 1e-6; X = (X_all - mu) / sd
    ifo = IsolationForest(n_estimators=200, max_samples=4096, random_state=seed, n_jobs=-1).fit(X[ben & tr])
    oc = {"IsolationForest": -ifo.score_samples(X), "Autoencodeur": ae_score(fit_ae(X[ben & tr], seed), X)}
    yv = (~ben).astype(np.int8)
    for name in ("RF", "XGBoost"):
        s = fit_sup(name, X[tr], yv[tr], seed)(X[te])
        add(seed=seed, model=name, protocol="P-V", family="ALL", alpha=None, threshold_rule="0.5", **metrics(s, yv[te], 0.5))
    for name, s_all in oc.items():
        s = s_all[te]
        add(seed=seed, model=name, protocol="P-V", family="ALL", alpha=None, threshold_rule="best-F1 on test", **metrics(s, yv[te], best_f1_thr(s, yv[te])))
    log(f"A1 seed {seed} P-V done")
    for fm in FAMS:
        known = ~ben & (fam != fm); test_m = (ben & te) | (fam == fm); yt = (~ben[test_m]).astype(np.int8)
        scores = dict(oc); trm = (ben & tr) | (known & tr)
        f = fit_sup("XGBoost", X[trm], (~ben[trm]).astype(np.int8), seed)
        scores["XGBoost"] = np.zeros(len(X), dtype=np.float32); idx = np.where(test_m | (ben & va))[0]; scores["XGBoost"][idx] = f(X[idx])
        for name, s_all in scores.items():
            thr = np.quantile(s_all[ben & va], 0.98)
            add(seed=seed, model=name, protocol="P-Z", family=fm, alpha=0.02, threshold_rule="benign-val q0.98", **metrics(s_all[test_m], yt, thr))
    log(f"A1 seed {seed} P-Z done")
    pl.DataFrame(rows).write_csv(OUT / "raw_results_allfeat.csv")
log("A1 ALL DONE")
