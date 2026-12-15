"""Tables and figures for the CIGPO results paper, from results/raw_results.csv."""
import sys, json
import numpy as np, polars as pl
from scipy.stats import kendalltau, wilcoxon
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.stdout.reconfigure(encoding="utf-8")
R = pl.read_csv(sys.argv[1]); OUT = sys.argv[2]
MODELS = ["RF", "XGBoost", "IsolationForest", "Autoencodeur"]
FAMS = sorted(set(R.filter(pl.col("family") != "ALL")["family"].to_list()))
res = {}

# T1: vendor dossier (P-V, ALL) vs PREUVE-ZD (P-Z, alpha 2%), mean over seeds (and families for P-Z)
pv = R.filter((pl.col("protocol") == "P-V") & (pl.col("family") == "ALL")).group_by("model").agg(
    [pl.col(c).mean().alias(c) for c in ("accuracy", "f1", "recall", "far")] + [pl.col("accuracy").std().alias("acc_sd")])
def pz(alpha):
    d = R.filter((pl.col("protocol") == "P-Z") & (pl.col("alpha") == alpha))
    per_seed = d.group_by(["model", "seed"]).agg([pl.col("recall").mean().alias("rec"), pl.col("recall").min().alias("worst"), pl.col("far").mean().alias("far")])
    return per_seed.group_by("model").agg([pl.col("rec").mean(), pl.col("rec").std().alias("rec_sd"), pl.col("worst").mean(), pl.col("far").mean()])
pz2, pz1, pz01 = pz(0.02), pz(0.01), pz(0.001)
pleak = R.filter(pl.col("protocol") == "P-L").group_by(["model", "seed"]).agg([pl.col("recall").mean().alias("rec"), pl.col("far").mean().alias("far"), pl.col("f1").mean().alias("f1")]).group_by("model").agg([pl.col("rec").mean(), pl.col("far").mean(), pl.col("f1").mean()])
T1 = []
for m in MODELS:
    a = pv.filter(pl.col("model") == m).row(0, named=True); b = pz2.filter(pl.col("model") == m).row(0, named=True)
    c = pz01.filter(pl.col("model") == m).row(0, named=True); l = pleak.filter(pl.col("model") == m).row(0, named=True)
    T1.append(dict(model=m, pv_acc=a["accuracy"], pv_f1=a["f1"], pv_recall=a["recall"], pv_far=a["far"],
                   pz2_rec=b["rec"], pz2_sd=b["rec_sd"], pz2_worst=b["worst"], pz2_far=b["far"],
                   pz01_rec=c["rec"], pz01_worst=c["worst"], pz01_far=c["far"],
                   pl_rec=l["rec"], pl_far=l["far"]))
res["T1"] = T1

# T2: per-family recall: P-V (family known) vs P-Z alpha 2% vs P-L
T2 = []
for m in MODELS:
    for f in FAMS:
        g = lambda p, extra=True: R.filter((pl.col("model") == m) & (pl.col("family") == f) & (pl.col("protocol") == p) & extra)
        T2.append(dict(model=m, family=f,
                       pv=g("P-V")["recall"].mean(),
                       pz2=g("P-Z", pl.col("alpha") == 0.02)["recall"].mean(),
                       pz01=g("P-Z", pl.col("alpha") == 0.001)["recall"].mean(),
                       pl=g("P-L")["recall"].mean(), pl_far=g("P-L")["far"].mean()))
res["T2"] = T2

# rankings
rank_pv = sorted(MODELS, key=lambda m: -[t for t in T1 if t["model"] == m][0]["pv_f1"])
rank_pz = sorted(MODELS, key=lambda m: -[t for t in T1 if t["model"] == m][0]["pz2_rec"])
rank_worst = sorted(MODELS, key=lambda m: -[t for t in T1 if t["model"] == m][0]["pz2_worst"])
res["rank_pv_f1"] = rank_pv; res["rank_pz_mean"] = rank_pz; res["rank_pz_worst"] = rank_worst
res["kendall_pv_vs_pz"] = kendalltau([rank_pv.index(m) for m in MODELS], [rank_pz.index(m) for m in MODELS])[0]

# paired test P-Z vs P-L recall (family x seed pairs), alpha 2%
W = {}
for m in MODELS:
    a = R.filter((pl.col("model") == m) & (pl.col("protocol") == "P-Z") & (pl.col("alpha") == 0.02)).sort(["seed", "family"])
    b = R.filter((pl.col("model") == m) & (pl.col("protocol") == "P-L")).sort(["seed", "family"])
    d = b["recall"].to_numpy() - a["recall"].to_numpy()
    W[m] = dict(mean_gain=float(d.mean()), p=float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0,
                far_pl=float(b["far"].mean()), far_pz=float(a["far"].mean()))
res["leak_vs_pz"] = W

# operational translation: alerts per million benign observations and PPV at low prevalence
OPS = []
for t in T1:
    for lab, rec, far in (("P-V (dossier)", t["pv_recall"], t["pv_far"]), ("P-Z 2 %", t["pz2_rec"], t["pz2_far"]), ("P-Z 0,1 %", t["pz01_rec"], t["pz01_far"])):
        row = dict(model=t["model"], setting=lab, recall=rec, far=far, false_alerts_per_million=far * 1e6)
        for pi in (1e-2, 1e-3, 1e-4):
            row[f"ppv_{pi}"] = rec * pi / max(rec * pi + far * (1 - pi), 1e-12)
        OPS.append(row)
res["OPS"] = OPS
# native CICIoT2023 class mix: what a headline figure on the published dataset would show
import os
nat = json.load(open(os.path.join(os.path.dirname(sys.argv[1]), "native_counts.json")))
tot = nat["total_labelled"]; pi = {k: v / tot for k, v in nat["families"].items()}
NATIVE = []
for m in MODELS:
    t = [x for x in T1 if x["model"] == m][0]
    rec_pv = {f: [x for x in T2 if x["model"] == m and x["family"] == f][0]["pv"] for f in FAMS}
    rec_pz = {f: [x for x in T2 if x["model"] == m and x["family"] == f][0]["pz2"] for f in FAMS}
    att = sum(pi[f] for f in FAMS)
    NATIVE.append(dict(model=m,
        pv_acc_native=sum(pi[f] * rec_pv[f] for f in FAMS) + pi["Benign"] * (1 - t["pv_far"]),
        pv_recall_native=sum(pi[f] * rec_pv[f] for f in FAMS) / att,
        pz2_recall_native=sum(pi[f] * rec_pz[f] for f in FAMS) / att,
        pz2_recall_equal=t["pz2_rec"], pv_acc_sample=t["pv_acc"]))
res["NATIVE"] = NATIVE; res["native_pi"] = pi
af = os.path.join(os.path.dirname(sys.argv[1]), "raw_results_allfeat.csv")
if os.path.exists(af):
    A = pl.read_csv(af); AF = []
    for m in MODELS:
        a = A.filter((pl.col("model") == m) & (pl.col("protocol") == "P-V"))
        z = A.filter((pl.col("model") == m) & (pl.col("protocol") == "P-Z"))
        AF.append(dict(model=m, pv_acc=a["accuracy"].mean(), pv_f1=a["f1"].mean(), pv_far=a["far"].mean(),
                       pz2_rec=z["recall"].mean() if z.height else None, pz2_far=z["far"].mean() if z.height else None))
    res["ALLFEAT"] = AF
json.dump(res, open(f"{OUT}/summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)

# ---- figures
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11})
TXT, TXT2, GRID = "#191919", "#666666", "#e3e3e3"; C1, C2 = "#257de0", "#eb6834"
fig, ax = plt.subplots(figsize=(6.3, 3.3), dpi=300)
x = np.arange(len(MODELS)); w = 0.36
a = [t["pv_recall"] for t in T1]; b = [t["pz2_rec"] for t in T1]
ax.bar(x - w/2 - 0.01, a, w, color=C1, label="Dossier « fournisseur » (partition aléatoire)")
ax.bar(x + w/2 + 0.01, b, w, color=C2, label="Protocole PREUVE-ZD (famille inconnue, FAR 2 %)")
for i in range(len(MODELS)):
    ax.text(x[i] - w/2 - 0.01, a[i] + 0.015, f"{a[i]:.2f}", ha="center", fontsize=9, color=TXT)
    ax.text(x[i] + w/2 + 0.01, b[i] + 0.015, f"{b[i]:.2f}", ha="center", fontsize=9, color=TXT)
ax.set_xticks(x); ax.set_xticklabels(["Random Forest", "XGBoost", "Isolation Forest", "Autoencodeur"], color=TXT)
ax.set_ylabel("Rappel (taux de détection)", color=TXT2); ax.set_ylim(0, 1.18)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.spines["left"].set_color(GRID); ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(colors=TXT2)
ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=1)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_protocoles.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.3, 3.4), dpi=300)
M = np.array([[ [t for t in T2 if t["model"] == m and t["family"] == f][0]["pz2"] for f in FAMS] for m in MODELS])
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(FAMS))); ax.set_xticklabels(FAMS, fontsize=10)
ax.set_yticks(range(len(MODELS))); ax.set_yticklabels(["Random Forest", "XGBoost", "Isolation Forest", "Autoencodeur"], fontsize=10)
for i in range(len(MODELS)):
    for j in range(len(FAMS)):
        ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=9, color="white" if M[i, j] > 0.6 else TXT)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("Rappel sur la famille inconnue", color=TXT2)
for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_familles.png"); plt.close(fig)
print(json.dumps({k: v for k, v in res.items() if k not in ("T2", "OPS")}, indent=1, ensure_ascii=False, default=float))
for r in OPS: print(r)
for r in T2: print(r)
