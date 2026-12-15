"""CIGPO 2026 - Does the evaluation protocol change the verdict on a zero-day detector?

Protocol (fixed before the first run, 2026-11-30):
  Data   : CICIoT2023 stratified sample (iot-zeroday-cascade/data/processed), 7 attack families.
           Cap 10,000 rows per raw attack label, all benign rows. IAT and Time_To_Live dropped
           (suspected capture shortcuts, see cascade protocol amendment A1).
  Models : RF, XGBoost (supervised, binary benign/attack), Isolation Forest, autoencoder
           (one-class, benign-only training).
  Splits : per seed, every class (benign and each raw attack label) split 60/15/25 train/val/test.
  P-V  "vendor dossier"  : random split, all families known. Supervised threshold 0.5;
                           one-class threshold = best F1 on the test set (common practice).
  P-Z  "PREUVE-ZD"       : leave-one-family-out. Family f never used for training, scaling or
                           thresholds. Threshold = (1-alpha) quantile of scores on benign
                           validation rows, alpha in {2%, 1%, 0.1%}. Test = benign test + all rows of f.
  P-L  "leaky zero-day"  : same scores as P-Z, threshold = best F1 on the P-Z test set.
  Seeds  : 0, 1, 2.
Outputs: results/raw_results.csv (one row per seed x model x protocol x family x alpha),
         results/duplicates.json.
"""
import json, sys, time, math
from pathlib import Path
import numpy as np, polars as pl
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import f1_score, precision_recall_curve
import xgboost as xgb
import torch, torch.nn as nn

sys.stdout.reconfigure(encoding="utf-8")
SRC = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [0, 1, 2]; ALPHAS = [0.02, 0.01, 0.001]; CAP = 10_000
DEV = "cuda" if torch.cuda.is_available() else "cpu"
LOG = open(OUT / "log.txt", "a", encoding="utf-8")
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(map(str, a)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

df = pl.read_parquet(SRC)
df = pl.concat([df.filter(pl.col("family") == "Benign"),
                df.filter(pl.col("family") != "Benign").group_by("label", maintain_order=True)
                  .map_groups(lambda g: g.sample(n=min(CAP, g.height), seed=0))])
FEATS = [c for c in df.columns if c not in ("label", "family", "IAT", "Time_To_Live")]
X_all = df.select(FEATS).to_numpy().astype(np.float64)
X_all = np.sign(X_all) * np.log1p(np.abs(X_all))
X_all = np.nan_to_num(X_all, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
fam = df["family"].to_numpy(); lab = df["label"].to_numpy()
FAMS = sorted(set(fam) - {"Benign"})
log(f"rows={len(df)} feats={len(FEATS)} families={FAMS}", {f: int((fam == f).sum()) for f in FAMS + ['Benign']})

def split_idx(seed):
    rng = np.random.default_rng(seed); part = np.empty(len(lab), dtype=np.int8)  # 0 train 1 val 2 test
    for l in np.unique(lab):
        idx = np.where(lab == l)[0]; rng.shuffle(idx); n = len(idx)
        a, b = int(0.60 * n), int(0.75 * n); part[idx[:a]] = 0; part[idx[a:b]] = 1; part[idx[b:]] = 2
    return part

class AE(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.e = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 8))
        s.d = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, d))
    def forward(s, x): return s.d(s.e(x))

def fit_ae(Xtr, seed):
    torch.manual_seed(seed); m = AE(Xtr.shape[1]).to(DEV); opt = torch.optim.Adam(m.parameters(), 1e-3)
    T = torch.tensor(Xtr, device=DEV); n = len(T)
    for ep in range(25):
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, 1024):
            b = T[perm[i:i + 1024]]; opt.zero_grad(); loss = ((m(b) - b) ** 2).mean(); loss.backward(); opt.step()
    m.eval(); return m

def ae_score(m, X):
    with torch.no_grad():
        out = []
        for i in range(0, len(X), 65536):
            b = torch.tensor(X[i:i + 65536], device=DEV); out.append(((m(b) - b) ** 2).mean(1).cpu().numpy())
    return np.concatenate(out)

def fit_sup(name, X, y, seed):
    if name == "RF":
        m = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed, min_samples_leaf=2); m.fit(X, y)
        return lambda Z: m.predict_proba(Z)[:, 1]
    m = xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist", device=DEV,
                          random_state=seed, eval_metric="logloss"); m.fit(X, y)
    return lambda Z: m.predict_proba(Z)[:, 1]

def metrics(scores, y, thr):
    pred = scores > thr; tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    rec = tp / max(tp + fn, 1); far = fp / max(fp + tn, 1); prec = tp / max(tp + fp, 1)
    acc = (tp + tn) / len(y); f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return dict(recall=rec, far=far, precision=prec, accuracy=acc, f1=f1, n_pos=int(y.sum()), n_neg=int((y == 0).sum()))

def best_f1_thr(scores, y):
    p, r, t = precision_recall_curve(y, scores); f = 2 * p * r / np.maximum(p + r, 1e-12)
    return t[int(np.argmax(f[:-1]))]

rows = []
def add(**k): rows.append(k)
dup_report = {}
for seed in SEEDS:
    part = split_idx(seed); ben = fam == "Benign"
    tr, va, te = part == 0, part == 1, part == 2
    mu = X_all[ben & tr].mean(0); sd = X_all[ben & tr].std(0) + 1e-6
    X = (X_all - mu) / sd
    # ---- one-class models: benign train only (independent of the held-out family)
    t0 = time.time(); ifo = IsolationForest(n_estimators=200, max_samples=4096, random_state=seed, n_jobs=-1).fit(X[ben & tr])
    s_if = -ifo.score_samples(X); log(f"seed {seed} IF fitted {time.time()-t0:.0f}s")
    t0 = time.time(); ae = fit_ae(X[ben & tr], seed); s_ae = ae_score(ae, X); log(f"seed {seed} AE fitted {time.time()-t0:.0f}s")
    oc = {"IsolationForest": s_if, "Autoencodeur": s_ae}
    # ---- P-V: random split, all families known
    yv = (~ben).astype(np.int8)
    for name in ("RF", "XGBoost"):
        t0 = time.time(); f = fit_sup(name, X[tr], yv[tr], seed); s = f(X[te])
        add(seed=seed, model=name, protocol="P-V", family="ALL", alpha=None, threshold_rule="0.5", **metrics(s, yv[te], 0.5))
        for fm in FAMS:  # per-family recall under P-V (all families known)
            msk = fam[te] == fm
            add(seed=seed, model=name, protocol="P-V", family=fm, alpha=None, threshold_rule="0.5",
                **metrics(s[msk | ben[te]], yv[te][msk | ben[te]], 0.5))
        log(f"seed {seed} P-V {name} {time.time()-t0:.0f}s")
    for name, s_all in oc.items():
        s = s_all[te]; thr = best_f1_thr(s, yv[te])
        add(seed=seed, model=name, protocol="P-V", family="ALL", alpha=None, threshold_rule="best-F1 on test", **metrics(s, yv[te], thr))
        for fm in FAMS:
            msk = fam[te] == fm
            add(seed=seed, model=name, protocol="P-V", family=fm, alpha=None, threshold_rule="best-F1 on test",
                **metrics(s[msk | ben[te]], yv[te][msk | ben[te]], thr))
    # duplicate leakage under P-V: attack test rows whose exact vector occurs in train
    if seed == 0:
        keys = [hash(r.tobytes()) for r in X_all]
        trainset = set(k for k, m in zip(keys, tr) if m)
        att_te = np.where(te & ~ben)[0]; ben_te = np.where(te & ben)[0]
        dup_report = {"attack_test_rows": int(len(att_te)),
                      "attack_test_with_exact_duplicate_in_train": int(sum(keys[i] in trainset for i in att_te)),
                      "benign_test_rows": int(len(ben_te)),
                      "benign_test_with_exact_duplicate_in_train": int(sum(keys[i] in trainset for i in ben_te)),
                      "distinct_vectors_total": int(len(set(keys))), "rows_total": int(len(keys))}
        log("duplicates", dup_report)
    # ---- P-Z and P-L: leave-one-family-out
    for fm in FAMS:
        known = ~ben & (fam != fm)
        test_m = (ben & te) | (fam == fm)
        yt = (~ben[test_m]).astype(np.int8)
        scores = dict(oc)
        for name in ("RF", "XGBoost"):
            t0 = time.time(); trm = (ben & tr) | (known & tr)
            f = fit_sup(name, X[trm], (~ben[trm]).astype(np.int8), seed)
            scores[name] = np.zeros(len(X), dtype=np.float32)
            idx = np.where(test_m | (ben & va))[0]; scores[name][idx] = f(X[idx])
            log(f"seed {seed} LOFO {fm} {name} {time.time()-t0:.0f}s")
        for name, s_all in scores.items():
            sv = s_all[ben & va]; st = s_all[test_m]
            for a in ALPHAS:
                thr = np.quantile(sv, 1 - a)
                add(seed=seed, model=name, protocol="P-Z", family=fm, alpha=a, threshold_rule=f"benign-val q{1-a}", **metrics(st, yt, thr))
            add(seed=seed, model=name, protocol="P-L", family=fm, alpha=None, threshold_rule="best-F1 on test", **metrics(st, yt, best_f1_thr(st, yt)))
    pl.DataFrame(rows).write_csv(OUT / "raw_results.csv")
    log(f"seed {seed} done, {len(rows)} rows saved")
json.dump(dup_report, open(OUT / "duplicates.json", "w"), indent=1)
log("ALL DONE")
