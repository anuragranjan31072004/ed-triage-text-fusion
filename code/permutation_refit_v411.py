"""
permutation_refit_v411.py - shuffled-text control with refitting (R5, "shuffle controls").

For each permutation, the text branch is retrained inside the same patient-grouped
nested folds as the main analysis, but on training labels permuted at random, so it
can only learn noise. Its held-out scores are blended 70/30 with the nested-selected best vital-sign
model (p_best, the primary comparator), and the blend's AUROC and AP are compared
with that model alone, so the null matches the primary comparison. The same
gains against the vitals ensemble are also saved (keys ending in _ens). The
real text model's gain is compared with this null distribution of gains.

Usage: python permutation_refit_v411.py <ed_dir> <hosp_dir> <results_dir> <n_perm> [noref]
Writes results_dir/permutation_refit.csv and permutation_refit.json; with "noref", the
text model is the referral-free one (the word "transfer" removed) and the files end in _noref.
The 70/30 weight is the one chosen after exploratory analysis; the same permutations are also
scored at vitals weights 0.5-0.9 (key "sweep") to show the result does not hinge on that choice.
"""
import sys, os, json, importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location("tp", os.path.join(HERE, "triage_pipeline_v411.py"))
tp = importlib.util.module_from_spec(spec); spec.loader.exec_module(tp)
from evaluate_helpers import auc, ap

ed, hosp, res, NP = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
NOREF = len(sys.argv) > 5 and sys.argv[5] == "noref"
DROP = "transfer" if NOREF else None
TCOL = "p_text_noref" if NOREF else "p_text"
SUF = "_noref" if NOREF else ""
WV = (0.5, 0.6, 0.7, 0.8, 0.9)
df = tp.build_cohort(ed, hosp).set_index("stay_id")
P = pd.read_csv(os.path.join(res, "oof_predictions.csv"))
R = sorted(P.repeat.unique())

def gains(text_scores, base="p_best", wv=0.7):
    """Mean over repeats of AUROC/AP of the 70/30 blend, minus the vital-sign model alone."""
    da, dp = [], []
    for r in R:
        g = P[P.repeat == r]; y = g.y.values; e = g[base].values; t = text_scores[r]
        f = wv * e + (1 - wv) * t
        da.append(auc(y, f) - auc(y, e)); dp.append(ap(y, f) - ap(y, e))
    return float(np.mean(da)), float(np.mean(dp))

RT = {r: P[P.repeat == r][TCOL].values for r in R}
real = gains(RT)
real_e = gains(RT, "p_ens")
real_w = {w: gains(RT, "p_best", w) for w in WV}
rng = np.random.default_rng(2026)
rows = []
for k in range(NP):
    ts = {}
    for r in R:
        g = P[P.repeat == r]; out = np.empty(len(g))
        for f in sorted(g.fold.unique()):
            te_ids = g.loc[g.fold == f, "stay_id"].values
            tr = df.drop(index=te_ids).reset_index()
            te = df.loc[te_ids].reset_index()
            tr["y"] = rng.permutation(tr["y"].values)          # text branch sees permuted labels only
            C, _ = tp.inner_tune(lambda q, a, b: tp.pred_text(tp.fit_text(q, a, DROP), b, DROP), tp.TEXT_C, tr)
            out[(g.fold == f).values] = tp.pred_text(tp.fit_text(C, tr, DROP), te, DROP)
        ts[r] = out
    gb, ge = gains(ts), gains(ts, "p_ens")
    row = dict(perm=k, d_auroc=gb[0], d_ap=gb[1], d_auroc_ens=ge[0], d_ap_ens=ge[1])
    for w in WV: row[f"d_auroc_w{w}"] = gains(ts, "p_best", w)[0]
    rows.append(row)
    if (k + 1) % 20 == 0:
        print("perm", k + 1, flush=True)
D = pd.DataFrame(rows); D.to_csv(os.path.join(res, f"permutation_refit{SUF}.csv"), index=False)
out = dict(n=NP, real_d_auroc=real[0], real_d_ap=real[1],
           null_mean_auroc=float(D.d_auroc.mean()), null_mean_ap=float(D.d_ap.mean()),
           p_auroc=float((1 + (D.d_auroc >= real[0]).sum()) / (NP + 1)),
           p_ap=float((1 + (D.d_ap >= real[1]).sum()) / (NP + 1)),
           base="best", real_d_auroc_ens=real_e[0], real_d_ap_ens=real_e[1],
           p_auroc_ens=float((1 + (D.d_auroc_ens >= real_e[0]).sum()) / (NP + 1)),
           p_ap_ens=float((1 + (D.d_ap_ens >= real_e[1]).sum()) / (NP + 1)),
           n_exceed_auroc=int((D.d_auroc >= real[0]).sum()), n_exceed_ap=int((D.d_ap >= real[1]).sum()),
           text=TCOL, sweep={str(w): dict(real=real_w[w][0], null_mean=float(D[f"d_auroc_w{w}"].mean()),
                 n_exceed=int((D[f"d_auroc_w{w}"] >= real_w[w][0]).sum()),
                 p=float((1 + (D[f"d_auroc_w{w}"] >= real_w[w][0]).sum()) / (NP + 1))) for w in WV})
json.dump(out, open(os.path.join(res, f"permutation_refit{SUF}.json"), "w"), indent=1)
print(out)
