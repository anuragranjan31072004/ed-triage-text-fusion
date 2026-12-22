"""
evaluate_v411.py - base tables of Draft 4.11 (same as v4.10 evaluation), from the outputs of
triage_pipeline_v411.py. Metrics: computed on the pooled outer-fold predictions of each
repeat, then averaged over the 10 repeats. CIs: percentile intervals from 2,000 bootstrap
resamples of whole patients; differences paired on the same resamples (Sec. III-G).
Usage: python evaluate_v410.py results [n_boot] [n_shuffle]
Writes results/all_numbers.json plus one CSV per table.
"""
import sys, os, json
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
NB = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
NS = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
P = pd.read_csv(os.path.join(OUT, "oof_predictions.csv"))
V = pd.read_csv(os.path.join(OUT, "cohort_visits.csv"), parse_dates=["intime", "outtime", "dod"])
FT = json.load(open(os.path.join(OUT, "fold_tables.json")))
R = sorted(P["repeat"].unique())
P = P.merge(V[["stay_id", "hadm_id", "disposition", "acuity", "y_icu24", "outtime", "dod", "intime"]],
            on="stay_id", how="left")
NUMS = {}

# ------------------------------------------------------------------ metrics
def auc(y, p):
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(p); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def ap(y, p):
    if y.sum() == 0: return np.nan
    o = np.argsort(-p, kind="mergesort"); ys = y[o]; ps = p[o]
    tp = np.cumsum(ys); k = np.arange(1, len(ys) + 1)
    last = np.r_[ps[1:] != ps[:-1], True]; tp, k = tp[last], k[last]
    prec = tp / k; rec = tp / ys.sum()
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))

def trap(y, p):
    # precision-recall curve over distinct thresholds, trapezoidal area (as sklearn auc(recall, precision))
    o = np.argsort(-p, kind="mergesort"); ys = y[o]; ps = p[o]
    tp = np.cumsum(ys); k = np.arange(1, len(ys) + 1)
    last = np.r_[ps[1:] != ps[:-1], True]; tp, k = tp[last], k[last]
    prec = np.r_[1.0, tp / k]; rec = np.r_[0.0, tp / ys.sum()]
    return float(np.trapezoid(prec, rec))

class Ev:
    """Evaluator on a subset of visits with a given label column."""
    def __init__(self, mask=None, label="y", seed=2026):
        D = P if mask is None else P[mask(P)]
        self.D = D; self.label = label
        self.Y = {r: D.loc[D.repeat == r, label].values.astype(int) for r in R}
        sub = {r: D.loc[D.repeat == r, "subject_id"].values for r in R}
        self.pats = np.unique(D["subject_id"])
        idx = {r: {s: np.where(sub[r] == s)[0] for s in self.pats} for r in R}
        rng = np.random.default_rng(seed); self.draws = []
        for _ in range(NB):
            pick = rng.choice(self.pats, len(self.pats), replace=True)
            self.draws.append({r: np.concatenate([idx[r][s] for s in pick]) for r in R})
        self.cache = {}
        self.n = int(len(D) / len(R)); self.events = int(self.Y[R[0]].sum())
    def col(self, c):
        return {r: self.D.loc[self.D.repeat == r, c].values.astype(float) for r in R}
    def point(self, c, m):
        x = self.col(c); return float(np.nanmean([m(self.Y[r], x[r]) for r in R]))
    def boot(self, c, m):
        key = (c, m.__name__)
        if key not in self.cache:
            x = self.col(c)
            self.cache[key] = np.array([np.nanmean([m(self.Y[r][d[r]], x[r][d[r]]) for r in R]) for d in self.draws])
        return self.cache[key]
    def ci(self, c, m):
        return [float(v) for v in np.nanpercentile(self.boot(c, m), [2.5, 97.5])]
    def diff(self, a, b, m):
        d = self.boot(a, m) - self.boot(b, m)
        return [self.point(a, m) - self.point(b, m)] + [float(v) for v in np.nanpercentile(d, [2.5, 97.5])]
    def thr(self, c):
        x = self.col(c); t = self.col("t_" + c[2:]); out = []
        for r in R:
            pr = x[r] >= t[r]; y = self.Y[r] == 1
            tp = (pr & y).sum(); fp = (pr & ~y).sum(); fn = (~pr & y).sum(); tn = (~pr & ~y).sum()
            se = tp / (tp + fn); sp = tn / (tn + fp); pc = tp / max(tp + fp, 1)
            out.append((se, sp, pc, 2 * pc * se / max(pc + se, 1e-9)))
        return [float(v) for v in np.mean(out, axis=0)]

E = Ev()
r3 = lambda v: round(float(v), 3)

# ------------------------------------------------------------------ Table 3
MODELS = [("Logistic regression", "p_lr"), ("Random forest", "p_rf"), ("Gradient boosting", "p_gb"),
          ("Logistic regression + FE", "p_lr_fe"), ("Random forest + FE", "p_rf_fe"),
          ("Gradient boosting + FE", "p_gb_fe"), ("Vitals ensemble", "p_ens"), ("Text only", "p_text"),
          ("Fixed 70/30, raw", "p_fixed_raw"), ("Fixed 70/30, calibrated", "p_fixed_cal"),
          ("Margin, raw", "p_margin_raw"), ("Margin, calibrated", "p_margin_cal"),
          ("Reliability, calibrated", "p_reliab_cal")]
t3 = []
for lab, c in MODELS:
    se, sp, pc, f1 = E.thr(c)
    t3.append(dict(model=lab, key=c, AUROC=E.point(c, auc), AUROC_ci=E.ci(c, auc), AP=E.point(c, ap),
                   AP_ci=E.ci(c, ap), trap=E.point(c, trap), sens=se, spec=sp, prec=pc, F1=f1,
                   sd=float(np.std([auc(E.Y[r], E.col(c)[r]) for r in R]))))
NUMS["table3"] = t3
NUMS["max_sd_auroc"] = max(d["sd"] for d in t3)
fa = {}
for c in ("p_fixed_raw", "p_rf", "p_ens"):
    fa[c] = float(np.mean([auc(g["y"].values, g[c].values) for _, g in P.groupby(["repeat", "fold"])
                           if g["y"].nunique() > 1]))
NUMS["fold_avg_auroc"] = fa

# ------------------------------------------------------------------ Table 4
PAIRS = [("Vitals ensemble", "p_fixed_raw", "p_ens"), ("Logistic regression", "p_fixed_raw", "p_lr"),
         ("Random forest", "p_fixed_raw", "p_rf"), ("Gradient boosting", "p_fixed_raw", "p_gb"),
         ("Random forest + FE", "p_fixed_raw", "p_rf_fe"), ("Text only", "p_fixed_raw", "p_text"),
         ("Margin, raw (vs. raw)", "p_margin_raw", "p_fixed_raw"),
         ("Margin, cal. (vs. cal.)", "p_margin_cal", "p_fixed_cal"),
         ("Reliab., cal. (vs. cal.)", "p_reliab_cal", "p_fixed_cal")]
NUMS["table4"] = [dict(comparison=l, dAUROC=E.diff(a, b, auc), dAP=E.diff(a, b, ap)) for l, a, b in PAIRS]

# ------------------------------------------------------------------ Table S1
s1 = []
for w, c in (("0.8/0.2", "p_fixed_0.8"), ("0.7/0.3", "p_fixed_raw"), ("0.5/0.5", "p_fixed_0.5")):
    for mn, m in (("AUROC", auc), ("AP", ap)):
        s1.append(dict(weights=w, metric=mn, fusion=E.point(c, m), ci=E.ci(c, m),
                       minus_ens=E.diff(c, "p_ens", m), minus_rf=E.diff(c, "p_rf", m)))
NUMS["tableS1"] = s1

# ------------------------------------------------------------------ Table 6 ablations
NUMS["table6"] = [
    dict(component="Eng. features (LR)", dAUROC=E.diff("p_lr_fe", "p_lr", auc), dAP=E.diff("p_lr_fe", "p_lr", ap)),
    dict(component="Eng. features (RF)", dAUROC=E.diff("p_rf_fe", "p_rf", auc), dAP=E.diff("p_rf_fe", "p_rf", ap)),
    dict(component="Eng. features (GB)", dAUROC=E.diff("p_gb_fe", "p_gb", auc), dAP=E.diff("p_gb_fe", "p_gb", ap)),
    dict(component="Missing flags (fused)", dAUROC=E.diff("p_fixed_raw", "p_fixed_nomiss", auc),
         dAP=E.diff("p_fixed_raw", "p_fixed_nomiss", ap)),
    dict(component="Missing flags (LR + FE)", dAUROC=E.diff("p_lr_fe", "p_lr_fe_nomiss", auc),
         dAP=E.diff("p_lr_fe", "p_lr_fe_nomiss", ap)),
    dict(component="Age, sex, arrival etc.", dAUROC=E.diff("p_ens", "p_ens_nodemo", auc),
         dAP=E.diff("p_ens", "p_ens_nodemo", ap)),
    dict(component="Word \"transfer\" (fused)", dAUROC=E.diff("p_fixed_raw", "p_fixed_notr", auc),
         dAP=E.diff("p_fixed_raw", "p_fixed_notr", ap)),
    dict(component="Word \"transfer\" (text)", dAUROC=E.diff("p_text", "p_text_notr", auc),
         dAP=E.diff("p_text", "p_text_notr", ap))]
NUMS["lr_fe_nomiss"] = dict(with_flags=E.point("p_lr_fe", auc), without=E.point("p_lr_fe_nomiss", auc),
                            diff=E.diff("p_lr_fe", "p_lr_fe_nomiss", auc))
NUMS["text_notr_auroc"] = E.point("p_text_notr", auc)

# ------------------------------------------------------------------ Table 5 shuffle control
order = V.sort_values(["subject_id", "intime"])
vis = {s: g["stay_id"].tolist() for s, g in order.groupby("subject_id")}
stays = order["stay_id"].tolist(); pos = {s: i for i, s in enumerate(stays)}
nvis = {s: len(v) for s, v in vis.items()}
def scheme_perm(kind, rng):
    """Return mapping array m: visit i receives the text score of visit m[i] (positions in `stays`)."""
    m = np.arange(len(stays))
    if kind == "all":
        return rng.permutation(len(stays))
    if kind == "within":
        for s, v in vis.items():
            ix = [pos[x] for x in v]; m[ix] = rng.permutation(ix)
        return m
    if kind == "block":
        bysize = {}
        for s, n in nvis.items(): bysize.setdefault(n, []).append(s)
        for n, ss in bysize.items():
            tgt = rng.permutation(ss)
            for a, b in zip(ss, tgt):
                for i in range(n): m[pos[vis[a][i]]] = pos[vis[b][i]]
        return m
movable = {}
rng0 = np.random.default_rng(1)
movable["block"] = int(sum(n for n in nvis.values() if sum(1 for x in nvis.values() if x == n) > 1))
movable["within"] = int(sum(n for n in nvis.values() if n > 1))
NUMS["shuffle_movable"] = movable
# per repeat arrays in `stays` order
def arr(c):
    return {r: P[P.repeat == r].set_index("stay_id").loc[stays, c].values for r in R}
Yr = arr("y"); ens, txt, ensc, txtc = arr("p_ens"), arr("p_text"), arr("p_ens_cal"), arr("p_text_cal")
foldr = arr("fold")
relv = {(f["repeat"], f["fold"]): (np.array(f["rel_v"][0]), np.array(f["rel_v"][1])) for f in FT}
relt = {(f["repeat"], f["fold"]): (np.array(f["rel_t"][0]), np.array(f["rel_t"][1])) for f in FT}
def margin(p): return 2 * np.abs(p - 0.5)
def relw(tab, q):
    e, rt = tab; return rt[np.clip(np.searchsorted(e, margin(q), side="right") - 1, 0, 3)]
FIDX = {r: {int(f): np.where(foldr[r] == f)[0] for f in np.unique(foldr[r])} for r in R}
def relw_vec(tabs, r, q):
    out = np.empty(len(q))
    for f, ix in FIDX[r].items(): out[ix] = relw(tabs[(r, f)], q[ix])
    return out
WV = {r: relw_vec(relv, r, ensc[r]) for r in R}
def fused(rule, r, t, tc):
    if rule == "text": return t
    if rule == "fixed_raw": return 0.7 * ens[r] + 0.3 * t
    if rule == "fixed_cal": return 0.7 * ensc[r] + 0.3 * tc
    if rule == "margin_cal":
        w = margin(tc) / (margin(ensc[r]) + margin(tc) + 1e-9); return (1 - w) * ensc[r] + w * tc
    if rule == "reliab_cal":
        wt_ = relw_vec(relt, r, tc)
        w = wt_ / (WV[r] + wt_ + 1e-9); return (1 - w) * ensc[r] + w * tc
RULES = [("Text only", "text"), ("Fixed, raw", "fixed_raw"), ("Fixed, cal.", "fixed_cal"),
         ("Margin, cal.", "margin_cal"), ("Reliability, cal.", "reliab_cal")]
t5 = []
for lab, rule in RULES:
    real = float(np.mean([auc(Yr[r], fused(rule, r, txt[r], txtc[r])) for r in R]))
    row = dict(rule=lab, real=real)
    for kind in ("block", "within", "all"):
        rng = np.random.default_rng(7)
        null = np.empty(NS)
        for b in range(NS):
            m = scheme_perm(kind, rng)
            null[b] = np.mean([auc(Yr[r], fused(rule, r, txt[r][m], txtc[r][m])) for r in R])
        row[kind] = dict(mean=float(null.mean()), p=float((1 + (null >= real).sum()) / (NS + 1)))
    t5.append(row); print("shuffle", lab, flush=True)
NUMS["table5"] = t5

# ------------------------------------------------------------------ ESI comparison
P["esi_score"] = -P["acuity"]
Ee = Ev(lambda d: d["acuity"].notna())
esi = dict(n=Ee.n, events=Ee.events, auroc=Ee.point("esi_score", auc), fused=Ee.point("p_fixed_raw", auc),
           d_auroc=Ee.diff("p_fixed_raw", "esi_score", auc), ap=Ee.point("esi_score", ap),
           fused_ap=Ee.point("p_fixed_raw", ap), d_ap=Ee.diff("p_fixed_raw", "esi_score", ap),
           trap=Ee.point("esi_score", trap))
s = V[V.acuity.notna()]; pr = s.acuity <= 2
esi["sens_le2"] = float((pr & (s.y == 1)).sum() / (s.y == 1).sum())
esi["spec_le2"] = float((~pr & (s.y == 0)).sum() / (s.y == 0).sum())
P["esi_most"] = -P["acuity"].fillna(0); P["esi_least"] = -P["acuity"].fillna(6)
esi["most_urgent"] = dict(auroc=E.point("esi_most", auc), fused=E.point("p_fixed_raw", auc),
                          d=E.diff("p_fixed_raw", "esi_most", auc))
esi["least_urgent"] = dict(auroc=E.point("esi_least", auc), d=E.diff("p_fixed_raw", "esi_least", auc))
NUMS["esi"] = esi

# ------------------------------------------------------------------ Table 7 sensitivity analyses
unlinked = P["hadm_id"].isna()
unknown = unlinked & (P["disposition"] != "HOME")
early_death = unlinked & (P["disposition"] == "HOME") & P["dod"].notna() & \
              ((P["dod"] - P["outtime"].dt.normalize()).dt.days.between(0, 7))
P["y_obs"] = np.where(early_death, 1, P["y"])
dup = V[V.hadm_id.notna() & V.hadm_id.duplicated(keep=False)].sort_values("intime")
drop_dup = set(dup.groupby("hadm_id")["stay_id"].first())
first = set(V.sort_values("intime").groupby("subject_id")["stay_id"].first())
NUMS["sens_definitions"] = dict(unknown=int(unknown.sum() / len(R)), early_death=int(early_death.sum() / len(R)),
                                dup_dropped=len(drop_dup))
SENS = [("Primary (all visits)", None, "y"),
        ("Linked visits only", lambda d: d["hadm_id"].notna(), "y"),
        ("Observable outcomes", lambda d: ~(d["hadm_id"].isna() & (d["disposition"] != "HOME")), "y_obs"),
        ("ICU within 24 h, or death", None, "y_icu24"),
        ("Shared episode once", lambda d: ~d["stay_id"].isin(drop_dup), "y"),
        ("First visit only", lambda d: d["stay_id"].isin(first), "y")]
t7 = []
for lab, mask, lbl in SENS:
    e = E if (mask is None and lbl == "y") else Ev(mask, lbl)
    row = dict(analysis=lab, events=e.events, visits=e.n)
    for mn, m in (("AUROC", auc), ("AP", ap)):
        row[mn] = dict(ens=e.point("p_ens", m), rf=e.point("p_rf", m), fixed=e.point("p_fixed_raw", m),
                       d_ens=e.diff("p_fixed_raw", "p_ens", m), d_rf=e.diff("p_fixed_raw", "p_rf", m))
    t7.append(row)
NUMS["table7"] = t7

# ------------------------------------------------------------------ Table 8 calibration
def calib(y, p):
    from sklearn.linear_model import LogisticRegression
    brier = float(np.mean((p - y) ** 2))
    bins = np.minimum((p * 10).astype(int), 9); ece = 0.0
    for b in range(10):
        m = bins == b
        if m.any(): ece += m.mean() * abs(p[m].mean() - y[m].mean())
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    lr = LogisticRegression(C=1e6, max_iter=2000).fit(z.reshape(-1, 1), y)
    return brier, ece, float(lr.intercept_[0]), float(lr.coef_[0, 0])
t8 = []
for lab, c in (("Vitals ensemble", "p_ens"), ("Vitals ens., Platt", "p_ens_cal"), ("Text", "p_text"),
               ("Text, Platt", "p_text_cal"), ("Fixed, raw", "p_fixed_raw"), ("Fixed, Platt", "p_fixed_cal"),
               ("Margin, Platt", "p_margin_cal"), ("Reliability, Platt", "p_reliab_cal")):
    x = E.col(c); v = np.mean([calib(E.Y[r], x[r]) for r in R], axis=0)
    t8.append(dict(score=lab, brier=v[0], ece=v[1], intercept=v[2], slope=v[3]))
NUMS["table8"] = t8

# ------------------------------------------------------------------ Table 9 alerts
fx = next(d for d in t3 if d["key"] == "p_fixed_raw"); se, sp = fx["sens"], fx["spec"]
def alerts(prev):
    pos = 1000 * prev; neg = 1000 - pos
    c, mi, fa_ = pos * se, pos * (1 - se), neg * (1 - sp)
    return dict(caught=c, missed=mi, false_alarms=fa_, precision=c / (c + fa_), alerts_per_catch=(c + fa_) / c)
prev = float(V.y.mean())
NUMS["table9"] = dict(sens=se, spec=sp, cohort_prev=prev, cohort=alerts(prev), assumed3=alerts(0.03))

# ------------------------------------------------------------------ branch share
v = np.mean([np.mean(np.abs(0.7 * (P[(P.repeat == f["repeat"]) & (P.fold == f["fold"])]["p_ens"] - f["ens_train_mean"])))
             for f in FT])
t = np.mean([np.mean(np.abs(0.3 * (P[(P.repeat == f["repeat"]) & (P.fold == f["fold"])]["p_text"] - f["text_train_mean"])))
             for f in FT])
NUMS["branch_share_vitals"] = float(v / (v + t))

# ------------------------------------------------------------------ SHAP
sh = pd.read_csv(os.path.join(OUT, "shap_tab.csv"))
imp = sh.assign(a=sh.shap.abs()).groupby(["model", "input"])["a"].mean().unstack(0)
NUMS["shap_importance"] = imp.round(5).to_dict()
NUMS["shap_spearman"] = dict(rf_gb=float(spearmanr(imp["rf"], imp["gb"]).correlation),
                             lr_rf=float(spearmanr(imp["lr"], imp["rf"]).correlation),
                             lr_gb=float(spearmanr(imp["lr"], imp["gb"]).correlation))
top3 = {}
for m in ("rf", "gb"):
    g = sh[sh.model == m].assign(a=lambda d: d.shap.abs()).groupby(["repeat", "fold", "input"])["a"].mean()
    top3[m] = int(sum("Prior ED visits" in g.loc[k].nlargest(3).index for k in g.index.droplevel(2).unique()))
NUMS["prior_top3_folds"] = top3
NUMS["n_fold_models"] = len(FT)
# signed direction (Supplementary Table S3)
dirn = []
for (m, inp), g in sh.dropna(subset=["value"]).groupby(["model", "input"]):
    rho = spearmanr(g["value"], g["shap"]).correlation if g["value"].nunique() > 1 else np.nan
    dirn.append(dict(model=m, input=inp, rho=float(rho)))
NUMS["shap_direction"] = dirn
w = pd.read_csv(os.path.join(OUT, "shap_words.csv"))
npat = w.groupby("word")["subject_id"].nunique()
keep = [x for x in npat[npat >= 5].index if len(x) > 1]   # single letters are abbreviation fragments (l, r, n/v, s/p)
ws = w[w.word.isin(keep)].groupby("word")["shap"].mean().sort_values()
NUMS["word_shap"] = dict(negative=ws.head(5).round(3).to_dict(), positive=ws.tail(5).round(3).to_dict(),
                         n_words=int(len(ws)))
cohort = json.load(open(os.path.join(OUT, "cohort.json")))
NUMS["cohort"] = cohort
json.dump(NUMS, open(os.path.join(OUT, "all_numbers.json"), "w"), indent=1, default=float)
print("written", os.path.join(OUT, "all_numbers.json"))
