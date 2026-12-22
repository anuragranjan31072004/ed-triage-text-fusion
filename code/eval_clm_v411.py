"""Evaluate the clinical language-model baseline (clinical_lm_v411.py) with the fixed-prediction
patient-cluster bootstrap of the main analysis (2,000 resamples, seed 2026, metric averaged over the
10 CV repeats). Usage: python eval_clm_v411.py <clm_dir> <results411>  -> <results411>/clm_numbers.json"""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

D_, RES = sys.argv[1], sys.argv[2]
P = pd.read_csv(os.path.join(D_, "clm_oof.csv")).sort_values(["repeat", "stay_id"]).reset_index(drop=True)
R = sorted(P.repeat.unique()); assert len(R) == 10
Y = {r: P.loc[P.repeat == r, "y"].values.astype(int) for r in R}
sub = {r: P.loc[P.repeat == r, "subject_id"].values for r in R}
pats = np.unique(P.subject_id)
idx = {r: {s: np.where(sub[r] == s)[0] for s in pats} for r in R}
rng = np.random.default_rng(2026)
draws = []
for _ in range(2000):
    pk = rng.choice(pats, len(pats), replace=True)
    draws.append({r: np.concatenate([idx[r][s] for s in pk]) for r in R})
cache = {}
def col(c): return {r: P.loc[P.repeat == r, c].values.astype(float) for r in R}
def point(c, m): x = col(c); return float(np.mean([m(Y[r], x[r]) for r in R]))
def boot(c, m):
    k = (c, m.__name__)
    if k not in cache:
        x = col(c); cache[k] = np.array([np.mean([m(Y[r][d[r]], x[r][d[r]]) for r in R]) for d in draws])
    return cache[k]
def est(c, m): return [point(c, m)] + [float(v) for v in np.percentile(boot(c, m), [2.5, 97.5])]
def diff(a, b, m):
    d = boot(a, m) - boot(b, m)
    return [point(a, m) - point(b, m)] + [float(v) for v in np.percentile(d, [2.5, 97.5])]
A, AP = roc_auc_score, average_precision_score
OUT = {"model": "emilyalsentzer/Bio_ClinicalBERT (safetensors, refs/pr/16), mean-pooled last layer, frozen",
       "C_chosen": {n: {str(c): int(v) for c, v in P.groupby("p_" + n + "_C").size().items()} for n in ("emb", "emb_noref")},
       "single": {}, "diff": {}}
for c in ("text", "text_noref", "emb", "emb_noref", "best", "rf", "stack_best", "stack_emb", "stack_emb_noref", "fixed_raw", "fixed_emb"):
    OUT["single"][c] = {"auroc": est("p_" + c, A), "ap": est("p_" + c, AP)}
for name, a, b in (("emb - tfidf (text alone)", "emb", "text"), ("emb_noref - tfidf_noref", "emb_noref", "text_noref"),
                   ("stack_emb - best", "stack_emb", "best"), ("stack_emb - rf", "stack_emb", "rf"),
                   ("stack_emb - stack_tfidf", "stack_emb", "stack_best"), ("stack_emb_noref - best", "stack_emb_noref", "best"),
                   ("fixed_emb - best", "fixed_emb", "best"), ("fixed_emb - fixed_tfidf", "fixed_emb", "fixed_raw")):
    OUT["diff"][name] = {"auroc": diff("p_" + a, "p_" + b, A), "ap": diff("p_" + a, "p_" + b, AP)}
json.dump(OUT, open(os.path.join(RES, "clm_numbers.json"), "w"), indent=1)
for k, v in OUT["single"].items(): print(f"{k:18s} AUROC {v['auroc'][0]:.3f} ({v['auroc'][1]:.3f}-{v['auroc'][2]:.3f})  AP {v['ap'][0]:.3f}")
for k, v in OUT["diff"].items(): print(f"{k:26s} dAUROC {v['auroc'][0]:+.3f} ({v['auroc'][1]:+.3f},{v['auroc'][2]:+.3f})  dAP {v['ap'][0]:+.3f}")
print(OUT["C_chosen"])
