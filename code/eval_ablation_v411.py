"""Feature-group ablation evaluation (v4.11, Corrections-1 item 3).

Reads the out-of-fold predictions written by ablation_v411.py (abl_<config>.csv)
and evaluates them with the same fixed-prediction patient-cluster bootstrap as the
main analysis (2000 draws, seed 2026, metric averaged over the 10 CV repeats).

Usage: python eval_ablation_v411.py <results411> <abl_dir>
Writes <results411>/ablation_numbers.json
"""
import sys, os, json, glob
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

RES, ABL = sys.argv[1], sys.argv[2]
NB, SEED = 2000, 2026
P = pd.read_csv(os.path.join(RES, "oof_predictions.csv"))[["subject_id", "stay_id", "y", "repeat", "fold", "p_rf"]]
cfgs = sorted(os.path.basename(f)[4:-4] for f in glob.glob(os.path.join(ABL, "abl_*.csv")))
for c in cfgs:
    A = pd.read_csv(os.path.join(ABL, f"abl_{c}.csv")).rename(columns={"p": f"p_{c}"})
    P = P.merge(A[["repeat", "stay_id", f"p_{c}"]], on=["repeat", "stay_id"], how="left")
    assert P[f"p_{c}"].notna().all(), c
P = P.sort_values(["repeat", "stay_id"]).reset_index(drop=True)
R = sorted(P.repeat.unique())
Y = {r: P.loc[P.repeat == r, "y"].values.astype(int) for r in R}
sub = {r: P.loc[P.repeat == r, "subject_id"].values for r in R}
pats = np.unique(P.subject_id)
idx = {r: {s: np.where(sub[r] == s)[0] for s in pats} for r in R}
rng = np.random.default_rng(SEED)
draws = []
for _ in range(NB):
    pk = rng.choice(pats, len(pats), replace=True)
    draws.append({r: np.concatenate([idx[r][s] for s in pk]) for r in R})

def col(c): return {r: P.loc[P.repeat == r, c].values.astype(float) for r in R}
cache = {}
def point(c, m): x = col(c); return float(np.mean([m(Y[r], x[r]) for r in R]))
def boot(c, m):
    k = (c, m.__name__)
    if k not in cache:
        x = col(c)
        cache[k] = np.array([np.mean([m(Y[r][d[r]], x[r][d[r]]) for r in R]) for d in draws])
    return cache[k]
def ci(c, m): return [float(v) for v in np.percentile(boot(c, m), [2.5, 97.5])]
def diff(a, b, m):
    d = boot(a, m) - boot(b, m)
    return [point(a, m) - point(b, m)] + [float(v) for v in np.percentile(d, [2.5, 97.5])]

OUT = {"n_visits": int(len(P) / len(R)), "n_patients": int(len(pats)), "configs": {}}
assert np.max(np.abs(P["p_all_but_referral"] - P["p_rf"])) < 1e-9
for c in cfgs:
    pc = f"p_{c}"
    e = {"auroc": point(pc, roc_auc_score), "auroc_ci": ci(pc, roc_auc_score),
         "ap": point(pc, average_precision_score), "ap_ci": ci(pc, average_precision_score)}
    if c != "all":
        e["d_auroc_vs_all"] = diff(pc, "p_all", roc_auc_score)
        e["d_ap_vs_all"] = diff(pc, "p_all", average_precision_score)
    if c.startswith("clinical") and c != "clinical":
        e["d_auroc_vs_clinical"] = diff(pc, "p_clinical", roc_auc_score)
        e["d_ap_vs_clinical"] = diff(pc, "p_clinical", average_precision_score)
    OUT["configs"][c] = e
json.dump(OUT, open(os.path.join(RES, "ablation_numbers.json"), "w"), indent=1)
for c, e in OUT["configs"].items():
    s = f"{c:20s} AUROC {e['auroc']:.3f} ({e['auroc_ci'][0]:.3f}-{e['auroc_ci'][1]:.3f})  AP {e['ap']:.3f}"
    if "d_auroc_vs_all" in e: s += "  dAUROC vs all {:+.3f} ({:+.3f},{:+.3f})".format(*e["d_auroc_vs_all"])
    if "d_auroc_vs_clinical" in e: s += "  vs clin {:+.3f} ({:+.3f},{:+.3f})".format(*e["d_auroc_vs_clinical"])
    print(s)

# Full random forest (with the structured referral flag) against the text-fusion models
Q = pd.read_csv(os.path.join(RES, "oof_predictions.csv"))[["repeat", "stay_id", "p_stack_best", "p_best"]]
P = P.merge(Q, on=["repeat", "stay_id"], how="left"); assert P.p_stack_best.notna().all()
P = P.sort_values(["repeat", "stay_id"]).reset_index(drop=True); cache.clear()
OUT["all_vs_stacked"] = {"auroc": diff("p_all", "p_stack_best", roc_auc_score),
                         "ap": diff("p_all", "p_stack_best", average_precision_score)}
OUT["all_vs_best"] = {"auroc": diff("p_all", "p_best", roc_auc_score)}
json.dump(OUT, open(os.path.join(RES, "ablation_numbers.json"), "w"), indent=1)
print("all - stacked", OUT["all_vs_stacked"], "all - best", OUT["all_vs_best"])
