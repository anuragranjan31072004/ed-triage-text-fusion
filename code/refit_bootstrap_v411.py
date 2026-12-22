"""
refit_bootstrap_v411.py - bootstrap that repeats the whole modelling pipeline (R5 item 4).

Each resample draws 64 patients with replacement (all visits of a drawn patient come
along; copies of one patient keep the same id, so they always fall in the same fold),
then reruns one full patient-grouped nested cross-validation: tuning of all six
vital-sign models, selection of the best one on inner log loss, the text model, the
referral-free text model, the 70/30 blend and stacked fusion. AUROC and average
precision are computed on the resample's out-of-fold predictions. The spread of the
paired differences across resamples includes refitting variance.

Usage: python refit_bootstrap_v411.py <ed_dir> <hosp_dir> <out.csv> <first_seed> <n>
"""
import sys, os, importlib.util
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("tp", os.path.join(HERE, "triage_pipeline_v411.py"))
tp = importlib.util.module_from_spec(spec); spec.loader.exec_module(tp)
sys.path.insert(0, HERE)
from evaluate_helpers import auc, ap   # noqa: E402


def fold(tr, te):
    y = tr["y"].values; S, I = {}, {}
    for kind in ("lr", "rf", "gb"):
        for fe in (False, True):
            k = kind + ("_fe" if fe else "")
            p, inner = tp.inner_tune(lambda q, a, b: tp.fit_pred_tab(kind, q, a, b, fe), tp.GRID[kind], tr)
            S[k] = tp.fit_pred_tab(kind, p, tr, te, fe); I[k] = inner
    ll = {k: log_loss(y, np.clip(I[k], 1e-6, 1 - 1e-6)) for k in list(S)}
    kb = min(ll, key=ll.get); S["best"], I["best"] = S[kb], I[kb]
    for D in (S, I): D["ens"] = (D["rf_fe"] + D["gb_fe"]) / 2
    for name, drop in (("text", None), ("text_noref", "transfer")):
        C, inner = tp.inner_tune(lambda q, a, b: tp.pred_text(tp.fit_text(q, a, drop), b, drop), tp.TEXT_C, tr)
        S[name] = tp.pred_text(tp.fit_text(C, tr, drop), te, drop); I[name] = inner
    S["fixed_raw"] = 0.7 * S["ens"] + 0.3 * S["text"]
    for name, kt in (("stack_best", "text"), ("stack_best_noref", "text_noref")):
        F = lambda D: np.column_stack([tp.logit(D["best"]), tp.logit(D[kt])])
        m = LogisticRegression(C=1.0, max_iter=2000).fit(F(I), y)
        S[name] = m.predict_proba(F(S))[:, 1]
    S["_inner"] = I   # inner-fold predictions, used by clinical_lm_v411.py; ignored by one()
    return S


def one(df, seed):
    rng = np.random.default_rng(10_000 + seed)
    pats = df["subject_id"].unique()
    pick = rng.choice(pats, len(pats), replace=True)
    d = pd.concat([df[df.subject_id == s] for s in pick], ignore_index=True)
    perm = {s: i for i, s in enumerate(rng.permutation(np.unique(pick)))}
    g = d["subject_id"].map(perm).values
    out = []
    for a, b in GroupKFold(n_splits=5).split(d, groups=g):
        tr, te = d.iloc[a].reset_index(drop=True), d.iloc[b].reset_index(drop=True)
        S = fold(tr, te)
        o = pd.DataFrame({"y": te["y"].values, **{k: S[k] for k in
                          ("rf", "gb", "ens", "best", "text", "text_noref", "fixed_raw", "stack_best", "stack_best_noref")}})
        out.append(o)
    O = pd.concat(out, ignore_index=True); y = O["y"].values
    row = {"seed": seed}
    for k in O.columns[1:]:
        row["auc_" + k] = auc(y, O[k].values); row["ap_" + k] = ap(y, O[k].values)
    return row


if __name__ == "__main__":
    ed, hosp, out, s0, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    df = tp.build_cohort(ed, hosp)
    rows = []
    for s in range(s0, s0 + n):
        rows.append(one(df, s)); pd.DataFrame(rows).to_csv(out, index=False)
        print("resample", s, "done", flush=True)
