"""
evaluate_r5_v411.py - analyses added for reviewer round R5 (Draft 4.11).
Reads results411/ (triage_pipeline_v411.py), the refit bootstrap CSVs and the
permutation-refit JSON; writes results411/r5_numbers.json and two figures.

Primary hypothesis (designated at revision R5, after the Draft 4.10 results were
known; stated as such in the paper): stacked fusion of the nested-selected best
vital-sign model with the text model improves AUROC over that best vital-sign model.

Usage: python evaluate_r5_v411.py results411 rb_part1.csv,rb_part2.csv figures_dir
"""
import sys, os, json
import numpy as np
import pandas as pd
from scipy.stats import norm
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from evaluate_helpers import auc, ap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES, RBF, FIG = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
NB = 2000
P = pd.read_csv(os.path.join(RES, "oof_predictions.csv"))
V = pd.read_csv(os.path.join(RES, "cohort_visits.csv"))
P = P.merge(V[["stay_id", "hadm_id", "y_icu24", "temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp"]],
            on="stay_id", how="left")
R = sorted(P.repeat.unique()); OUT = {}
prev = float(V.y.mean())

class Ev:
    def __init__(self, mask=None, label="y", seed=2026):
        D = P if mask is None else P[mask(P)]
        self.D, self.label = D, label
        self.Y = {r: D.loc[D.repeat == r, label].values.astype(int) for r in R}
        sub = {r: D.loc[D.repeat == r, "subject_id"].values for r in R}
        pats = np.unique(D.subject_id); idx = {r: {s: np.where(sub[r] == s)[0] for s in pats} for r in R}
        rng = np.random.default_rng(seed)
        self.draws = []
        for _ in range(NB):
            pk = rng.choice(pats, len(pats), replace=True)
            self.draws.append({r: np.concatenate([idx[r][s] for s in pk]) for r in R})
        self.cache = {}; self.n = int(len(D) / len(R)); self.events = int(self.Y[R[0]].sum())
    def col(self, c): return {r: self.D.loc[self.D.repeat == r, c].values.astype(float) for r in R}
    def point(self, c, m): x = self.col(c); return float(np.mean([m(self.Y[r], x[r]) for r in R]))
    def boot(self, c, m):
        k = (c, m.__name__)
        if k not in self.cache:
            x = self.col(c); self.cache[k] = np.array([np.mean([m(self.Y[r][d[r]], x[r][d[r]]) for r in R]) for d in self.draws])
        return self.cache[k]
    def ci(self, c, m): return [float(v) for v in np.percentile(self.boot(c, m), [2.5, 97.5])]
    def diff(self, a, b, m):
        d = self.boot(a, m) - self.boot(b, m)
        return [self.point(a, m) - self.point(b, m)] + [float(v) for v in np.percentile(d, [2.5, 97.5])]

E = Ev()
def napr(v, pi=prev): return (v - pi) / (1 - pi)          # baseline-adjusted (normalised) AP

def calib(y, p):
    from sklearn.linear_model import LogisticRegression
    bins = np.minimum((p * 10).astype(int), 9); ece = sum((bins == b).mean() * abs(p[bins == b].mean() - y[bins == b].mean())
                                                         for b in range(10) if (bins == b).any())
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    lr = LogisticRegression(C=1e6, max_iter=2000).fit(z.reshape(-1, 1), y)
    return float(np.mean((p - y) ** 2)), float(ece), float(lr.intercept_[0]), float(lr.coef_[0, 0])

# ---------------- fusion strategies (all inside the nested loop) ----------------
MODELS = [("Best vital-sign model (nested selection)", "p_best"), ("Random forest", "p_rf"),
          ("Vitals ensemble", "p_ens"), ("Text only", "p_text"),
          ("Fixed blend (ensemble + text)", "p_fixed_raw"), ("Fixed blend, post-fusion Platt", "p_fixed_post"),
          ("Stacked fusion (best + text)", "p_stack_best"), ("Stacked fusion (ensemble + text)", "p_stack_ens"),
          ("Learned gating (best + text)", "p_gate_best"), ("Early fusion (one model)", "p_early"),
          ("Margin, calibrated (ensemble + text)", "p_margin_cal"), ("Reliability, calibrated (ensemble + text)", "p_reliab_cal")]
rows = []
for lab, c in MODELS:
    x = E.col(c); cal = np.mean([calib(E.Y[r], x[r]) for r in R], axis=0)
    a, p_ = E.point(c, auc), E.point(c, ap)
    rows.append(dict(model=lab, key=c, AUROC=a, AUROC_ci=E.ci(c, auc), AP=p_, AP_ci=E.ci(c, ap), nAP=napr(p_),
                     brier=cal[0], ece=cal[1], intercept=cal[2], slope=cal[3],
                     d_best_auroc=E.diff(c, "p_best", auc) if c != "p_best" else None,
                     d_best_ap=E.diff(c, "p_best", ap) if c != "p_best" else None))
OUT["strategies"] = rows

# ---------------- refit bootstrap (whole pipeline) ----------------
RB = pd.concat([pd.read_csv(f) for f in RBF if os.path.exists(f)], ignore_index=True)
OUT["refit_B"] = int(len(RB))
def rb(a, b, m="auc"):
    d = (RB[f"{m}_{a}"] - RB[f"{m}_{b}"]).values
    lo, hi = np.percentile(d, [2.5, 97.5]); se = float(np.std(d, ddof=1))
    p2 = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / len(d)))
    return dict(mean=float(d.mean()), lo=float(lo), hi=float(hi), se=se, p=p2)
fam = {"primary: stacked(best+text) - best, AUROC": rb("stack_best", "best"),
       "stacked(best+text) - best, AP": rb("stack_best", "best", "ap"),
       "fixed - best, AUROC": rb("fixed_raw", "best"), "fixed - best, AP": rb("fixed_raw", "best", "ap"),
       "fixed - ensemble, AUROC": rb("fixed_raw", "ens"), "fixed - ensemble, AP": rb("fixed_raw", "ens", "ap"),
       "fixed - random forest, AUROC": rb("fixed_raw", "rf"), "fixed - random forest, AP": rb("fixed_raw", "rf", "ap"),
       "stacked(best+text, no 'transfer') - best, AUROC": rb("stack_best_noref", "best"),
       "stacked(best+text, no 'transfer') - best, AP": rb("stack_best_noref", "best", "ap"),
       "stacked(best+text) - random forest, AUROC": rb("stack_best", "rf")}
# Holm correction over the secondary family (all except the primary)
sec = [k for k in fam if not k.startswith("primary")]
order = sorted(sec, key=lambda k: fam[k]["p"]); m = len(order); run = 0
for i, k in enumerate(order):
    run = max(run, min(1.0, (m - i) * fam[k]["p"])); fam[k]["p_holm"] = run
OUT["refit"] = fam
se = fam["primary: stacked(best+text) - best, AUROC"]["se"]
OUT["mdd_auroc"] = float((norm.ppf(0.975) + norm.ppf(0.80)) * se)   # 80% power, two-sided 5%
OUT["refit_point"] = {k: float(RB[f"auc_{k}"].mean()) for k in ("best", "stack_best", "fixed_raw", "ens", "rf")}
# fixed-prediction bootstrap for the same primary difference, for comparison
OUT["primary_fixedpred"] = dict(auroc=E.diff("p_stack_best", "p_best", auc), ap=E.diff("p_stack_best", "p_best", ap))
OUT["mdd_auroc_fixedpred"] = float((norm.ppf(0.975) + norm.ppf(0.80)) * np.std(E.boot("p_stack_best", auc) - E.boot("p_best", auc), ddof=1))

# ---------------- prespecified referral-free analysis, ESI, physiology, complete vitals ----------------
OUT["noref"] = dict(text=E.point("p_text_noref", auc), text_ap=E.point("p_text_noref", ap),
                    stack=E.point("p_stack_best_noref", auc), d_best_auroc=E.diff("p_stack_best_noref", "p_best", auc),
                    d_best_ap=E.diff("p_stack_best_noref", "p_best", ap))
OUT["esi_models"] = dict(rf_esi=E.point("p_rf_esi", auc), rf_esi_ap=E.point("p_rf_esi", ap),
                         stack_esi=E.point("p_stack_esi", auc), d_auroc=E.diff("p_stack_esi", "p_rf_esi", auc),
                         d_ap=E.diff("p_stack_esi", "p_rf_esi", ap))
OUT["physiology"] = dict(rf_phys=E.point("p_rf_phys", auc), rf=E.point("p_rf", auc),
                         d_auroc=E.diff("p_rf", "p_rf_phys", auc), d_ap=E.diff("p_rf", "p_rf_phys", ap))
vit = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp"]
Ec = Ev(lambda d: d[vit].notna().all(axis=1))
OUT["complete_vitals"] = dict(n=Ec.n, events=Ec.events, best=Ec.point("p_best", auc), stack=Ec.point("p_stack_best", auc),
                              d_auroc=Ec.diff("p_stack_best", "p_best", auc), d_ap=Ec.diff("p_stack_best", "p_best", ap))
El = Ev(lambda d: d["hadm_id"].notna())
Ei = Ev(None, "y_icu24")
OUT["coprimary"] = {nm: dict(n=e.n, events=e.events, best=e.point("p_best", auc), stack=e.point("p_stack_best", auc),
                             d_auroc=e.diff("p_stack_best", "p_best", auc), d_ap=e.diff("p_stack_best", "p_best", ap))
                    for nm, e in (("linked", El), ("icu24", Ei))}

# ---------------- thresholds: Youden vs 90% sensitivity ----------------
def thr(c, kind):
    x = E.col(c); t = E.col(("t_" if kind == "youden" else "t90_") + c[2:]); out = []
    for r in R:
        pr = x[r] >= t[r]; y = E.Y[r] == 1
        tp = (pr & y).sum(); fp = (pr & ~y).sum(); fn = (~pr & y).sum(); tn = (~pr & ~y).sum()
        out.append((tp / (tp + fn), tn / (tn + fp), tp / max(tp + fp, 1), (tp + fp) / len(y)))
    se_, sp_, ppv, rate = np.mean(out, axis=0)
    return dict(sens=float(se_), spec=float(sp_), ppv=float(ppv), alerts_per_1000=float(1000 * rate),
                alerts_per_catch=float(rate / (prev * se_)))
OUT["thresholds"] = {lab: {k: thr(c, k) for k in ("youden", "sens90")}
                     for lab, c in (("Best vital-sign model", "p_best"), ("Stacked fusion", "p_stack_best"),
                                    ("Fixed blend (ensemble + text)", "p_fixed_raw"))}

# ---------------- decision curve ----------------
ths = np.arange(0.05, 0.61, 0.01)
def nb(c):
    x = E.col(c)
    return np.mean([[((x[r] >= t) & (E.Y[r] == 1)).mean() - ((x[r] >= t) & (E.Y[r] == 0)).mean() * t / (1 - t)
                     for t in ths] for r in R], axis=0)
NBc = {lab: nb(c) for lab, c in (("Best vital-sign model", "p_best"), ("Stacked fusion", "p_stack_best"),
                                 ("Fixed blend (ensemble + text)", "p_fixed_raw"))}
treat_all = prev - (1 - prev) * ths / (1 - ths)
OUT["dca"] = {k: {f"{t:.2f}": float(v) for t, v in zip(ths, arr)} for k, arr in NBc.items()}
OUT["dca_treat_all"] = {f"{t:.2f}": float(v) for t, v in zip(ths, treat_all)}
sel = lambda a, t: float(a[np.argmin(np.abs(ths - t))])
OUT["dca_summary"] = {k: {t: sel(a, t) for t in (0.1, 0.2, 0.3)} for k, a in NBc.items()}
OUT["dca_summary"]["Treat all"] = {t: sel(treat_all, t) for t in (0.1, 0.2, 0.3)}

# ---------------- permutation-refit control ----------------
pj = os.path.join(RES, "permutation_refit.json")
OUT["perm_refit"] = json.load(open(pj)) if os.path.exists(pj) else None
pjn = os.path.join(RES, "permutation_refit_noref.json")
OUT["perm_refit_noref"] = json.load(open(pjn)) if os.path.exists(pjn) else None

# ---------------- R5 follow-up additions ----------------
# Co-primary comparison against the plain random forest (the strongest vital-sign model on held-out data).
OUT["coprimary_rf_fixedpred"] = dict(auroc=E.diff("p_stack_best", "p_rf", auc), ap=E.diff("p_stack_best", "p_rf", ap))
OUT["selected_minus_rf_fixedpred"] = E.diff("p_best", "p_rf", auc)
cp = {"stacked - best": rb("stack_best", "best"), "stacked - random forest": rb("stack_best", "rf")}
o = sorted(cp, key=lambda k: cp[k]["p"]); run = 0
for i, k in enumerate(o):
    run = max(run, min(1.0, (2 - i) * cp[k]["p"])); cp[k]["p_holm"] = run
OUT["coprimary_refit"] = cp
OUT["coprimary_refit_ap"] = {"stacked - best": rb("stack_best", "best", "ap"), "stacked - random forest": rb("stack_best", "rf", "ap")}
# Monte Carlo error of refit interval endpoints, and agreement of three independent batches (seeds 0-149, 150-574, 575-999).
mc_rng = np.random.default_rng(11)
def mc(a, b):
    d = (RB[f"auc_{a}"] - RB[f"auc_{b}"]).values
    bs = np.array([np.percentile(d[mc_rng.integers(0, len(d), len(d))], [2.5, 97.5]) for _ in range(2000)])
    runs = {}
    for nm, msk in (("run1", RB.seed < 150), ("run2", (RB.seed >= 150) & (RB.seed < 575)), ("run3", RB.seed >= 575)):
        dd = d[msk.values]
        if len(dd): runs[nm] = dict(B=int(len(dd)), mean=float(dd.mean()), lo=float(np.percentile(dd, 2.5)),
                                   hi=float(np.percentile(dd, 97.5)))
    return dict(mcse_lo=float(bs[:, 0].std(ddof=1)), mcse_hi=float(bs[:, 1].std(ddof=1)), **runs)
OUT["refit_mc"] = {"stacked - best": mc("stack_best", "best"), "stacked - random forest": mc("stack_best", "rf"),
                   "fixed - best": mc("fixed_raw", "best"), "fixed - random forest": mc("fixed_raw", "rf"),
                   "stacked no transfer - best": mc("stack_best_noref", "best")}
# Table S1: fixed weights against the selected model and the random forest, with stacked fusion for reference.
s1 = []
for w, c in (("0.8/0.2", "p_fixed_0.8"), ("0.7/0.3", "p_fixed_raw"), ("0.5/0.5", "p_fixed_0.5"),
             ("Stacked (learned)", "p_stack_best")):
    for mn, m in (("AUROC", auc), ("AP", ap)):
        s1.append(dict(weights=w, metric=mn, fusion=E.point(c, m), ci=E.ci(c, m),
                       minus_best=E.diff(c, "p_best", m), minus_rf=E.diff(c, "p_rf", m)))
OUT["tableS1"] = s1
# Table S9: label-noise and outcome sensitivity analyses for stacked fusion against the selected model.
VV = pd.read_csv(os.path.join(RES, "cohort_visits.csv"), parse_dates=["intime", "outtime", "dod"])
unl = VV.hadm_id.isna()
ed_ = unl & (VV.disposition == "HOME") & VV.dod.notna() & (VV.dod - VV.outtime.dt.normalize()).dt.days.between(0, 7)
P["y_obs"] = P.stay_id.map(dict(zip(VV.stay_id, np.where(ed_, 1, VV.y))))
P = P.copy(); P["disp"] = P.stay_id.map(dict(zip(VV.stay_id, VV.disposition)))
dup = VV[VV.hadm_id.notna() & VV.hadm_id.duplicated(keep=False)].sort_values("intime")
drop_dup = set(dup.groupby("hadm_id")["stay_id"].first())
first = set(VV.sort_values("intime").groupby("subject_id")["stay_id"].first())
SENS = [("Primary (all visits)", None, "y"),
        ("Linked visits only", lambda d: d["hadm_id"].notna(), "y"),
        ("Observable outcomes", lambda d: ~(d["hadm_id"].isna() & (d["disp"] != "HOME")), "y_obs"),
        ("ICU within 24 h, or death", None, "y_icu24"),
        ("Shared episode once", lambda d: ~d["stay_id"].isin(drop_dup), "y"),
        ("First visit only", lambda d: d["stay_id"].isin(first), "y"),
        ("Complete vital signs", lambda d: d[vit].notna().all(axis=1), "y")]
t9 = []
for lab, mask, lbl in SENS:
    e = E if (mask is None and lbl == "y") else Ev(mask, lbl)
    row = dict(analysis=lab, events=e.events, visits=e.n)
    for mn, m in (("AUROC", auc), ("AP", ap)):
        row[mn] = dict(best=e.point("p_best", m), rf=e.point("p_rf", m), stack=e.point("p_stack_best", m),
                       d_best=e.diff("p_stack_best", "p_best", m), d_rf=e.diff("p_stack_best", "p_rf", m))
    t9.append(row)
OUT["tableS9"] = t9

# Referral word versus the labelling assumption (R5 follow-up, item 2): counts, and the referral
# ablation repeated on linked visits only (unlinked visits are labelled non-critical by assumption).
cc = VV.chiefcomplaint.fillna("").str.lower().str.contains(r"\btransfer\b")
lk = VV.hadm_id.notna()
OUT["transfer_counts"] = dict(n_transfer=int(cc.sum()), n_transfer_unlinked=int((cc & ~lk).sum()),
    linked_transfer_crit=int(VV.loc[lk & cc, "y"].sum()), linked_transfer_n=int((lk & cc).sum()),
    linked_other_crit=int(VV.loc[lk & ~cc, "y"].sum()), linked_other_n=int((lk & ~cc).sum()))
EL = Ev(lambda d: d["hadm_id"].notna())
OUT["transfer_linked"] = dict(events=EL.events, n=EL.n,
    text=EL.point("p_text", auc), text_ci=EL.ci("p_text", auc),
    text_noref=EL.point("p_text_noref", auc), text_noref_ci=EL.ci("p_text_noref", auc),
    d_stack=EL.diff("p_stack_best", "p_best", auc), d_stack_noref=EL.diff("p_stack_best_noref", "p_best", auc),
    d_stack_ap=EL.diff("p_stack_best", "p_best", ap), d_stack_noref_ap=EL.diff("p_stack_best_noref", "p_best", ap))
OUT["text_alone"] = dict(text=E.point("p_text", auc), text_ci=E.ci("p_text", auc),
    text_noref=E.point("p_text_noref", auc), text_noref_ci=E.ci("p_text_noref", auc))

# Permutation-control blends (70/30 and the weight sweep), recomputed as blend AUROC minus the
# selected model's AUROC with fixed-prediction 95% CIs, for the real and the referral-free text model.
WVS = (0.5, 0.6, 0.7, 0.8, 0.9)
for w in WVS:
    P[f"p_blend_t_{w}"] = w * P["p_best"] + (1 - w) * P["p_text"]
    P[f"p_blend_n_{w}"] = w * P["p_best"] + (1 - w) * P["p_text_noref"]
EB = Ev()
OUT["perm_blends"] = {str(w): dict(text=EB.diff(f"p_blend_t_{w}", "p_best", auc),
                                   noref=EB.diff(f"p_blend_n_{w}", "p_best", auc)) for w in WVS}
OUT["perm_blends_ap"] = dict(text=EB.diff("p_blend_t_0.7", "p_best", ap), noref=EB.diff("p_blend_n_0.7", "p_best", ap))
json.dump(OUT, open(os.path.join(RES, "r5_numbers.json"), "w"), indent=1, default=float)

# ---------------- figures ----------------
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "legend.frameon": False})
COL = {"Best vital-sign model": "#2a9d8f", "Stacked fusion": "#1f4e9c", "Fixed blend (ensemble + text)": "#c8692b"}
fig, ax = plt.subplots(figsize=(3.45, 2.4))
for k, a in NBc.items(): ax.plot(ths, a, color=COL[k], lw=1.8, label=k)
ax.plot(ths, treat_all, color="#6b6b6b", lw=1.0, ls="--", label="Treat all")
ax.axhline(0, color="#999999", lw=0.7, label="Treat none")
ax.set_xlim(0.05, 0.6); ax.set_ylim(-0.05, max(prev, 0.35) + 0.02)
ax.set_xlabel("Threshold probability"); ax.set_ylabel("Net benefit")
ax.legend(fontsize=6.3, loc="upper right"); ax.grid(color="#dddddd", lw=0.5); ax.set_axisbelow(True)
fig.savefig(os.path.join(FIG, "fig6_decision_curve.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "fig6_decision_curve.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.45, 2.6))
for lab, c, col, mk in (("Best vital-sign model", "p_best", "#2a9d8f", "o"), ("Fixed blend (ensemble + text)", "p_fixed_raw", "#c8692b", "s"),
                        ("Fixed blend, post-fusion Platt", "p_fixed_post", "#8a5a9b", "^"), ("Stacked fusion", "p_stack_best", "#1f4e9c", "D")):
    x = np.concatenate([E.col(c)[r] for r in R]); y = np.concatenate([E.Y[r] for r in R])
    q = np.quantile(x, np.linspace(0, 1, 6)); b = np.clip(np.searchsorted(q, x, side="right") - 1, 0, 4)
    mx = [x[b == i].mean() for i in range(5)]; my = [y[b == i].mean() for i in range(5)]
    ax.plot(mx, my, marker=mk, color=col, lw=1.2, ms=4, label=lab)
ax.plot([0, 1], [0, 1], color="#999999", lw=0.7, ls="--")
ax.set_xlim(0, 0.9); ax.set_ylim(0, 0.9)
ax.set_xlabel("Mean predicted risk (quintile)"); ax.set_ylabel("Observed critical share")
ax.legend(fontsize=6.3, loc="upper left"); ax.grid(color="#dddddd", lw=0.5); ax.set_axisbelow(True)
fig.savefig(os.path.join(FIG, "fig5_calibration.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "fig5_calibration.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
print("written", os.path.join(RES, "r5_numbers.json"))
