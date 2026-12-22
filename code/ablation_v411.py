"""
ablation_v411.py - feature-group ablation (clinical / administrative / referral / patient history).

Random forest, tuned exactly as in the main analysis (inner 4 grouped folds, min_samples_leaf
chosen by log loss), on the SAME outer folds and repeats as results411/oof_predictions.csv.
Input groups:
  vitals   six physiological vital signs              (clinical)
  pain     patient-reported pain score                 (clinical)
  demo     age, sex                                    (demographics)
  arrival  arrival by ambulance                        (administrative / workflow)
  missing  missing-value flags of the seven triage measurements (administrative / workflow)
  history  prior ED visits in the past 365 days        (patient history)
  referral "transfer" present in the typed complaint   (referral)
The configuration "all but referral" uses the main random forest's inputs in the same order and
must reproduce its out-of-fold predictions; the script checks this.

Usage: python ablation_v411.py <ed_dir> <hosp_dir> <results411_dir> <out_dir> [config ...]
Writes out_dir/abl_<config>.csv (repeat, fold, stay_id, p).
"""
import sys, os, importlib.util
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
spec = importlib.util.spec_from_file_location("tp", os.path.join(HERE, "triage_pipeline_v411.py"))
tp = importlib.util.module_from_spec(spec); spec.loader.exec_module(tp)

GROUPS = {"vitals": ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp"], "pain": ["pain"],
          "demo": ["age", "male"], "arrival": ["ambulance"], "history": ["prior_ed_365d"],
          "referral": ["referral"], "missing": [c + "_miss" for c in tp.VIT]}
ORDER = tp.VIT + ["age", "male", "ambulance", "prior_ed_365d", "referral"] + [c + "_miss" for c in tp.VIT]
ALL = list(GROUPS)
CONFIGS = {"all": ALL, "all_but_referral": [g for g in ALL if g != "referral"]}
for g in ALL:
    CONFIGS[f"drop_{g}"] = [h for h in ALL if h != g]
CONFIGS.update({"clinical": ["vitals", "pain"], "clinical_history": ["vitals", "pain", "history"],
                "clinical_admin": ["vitals", "pain", "arrival", "missing"],
                "clinical_referral": ["vitals", "pain", "referral"], "clinical_demo": ["vitals", "pain", "demo"]})


def matrix(tr, te, groups):
    cols = [c for c in ORDER if any(c in GROUPS[g] for g in groups)]
    A, B = tr.copy(), te.copy()
    for X in (A, B):
        for c in tp.VIT: X[c + "_miss"] = X[c].isna().astype(float)
    A, B = A[cols], B[cols]
    med = A.median()
    return A.fillna(med).fillna(0), B.fillna(med).fillna(0)


def fit_pred(p, tr, te, groups):
    A, B = matrix(tr, te, groups)
    m = RandomForestClassifier(n_estimators=200, min_samples_leaf=p, random_state=tp.SEED, n_jobs=1)
    return m.fit(A.values, tr["y"].values).predict_proba(B.values)[:, 1]


if __name__ == "__main__":
    ed, hosp, res, out = sys.argv[1:5]; os.makedirs(out, exist_ok=True)
    names = sys.argv[5:] or list(CONFIGS)
    df = tp.build_cohort(ed, hosp)
    df["referral"] = df["text"].str.contains(r"\btransfer\b", regex=True).astype(float)
    df = df.set_index("stay_id")
    P = pd.read_csv(os.path.join(res, "oof_predictions.csv"))
    for name in names:
        groups = CONFIGS[name]; rows = []
        for r in sorted(P.repeat.unique()):
            g = P[P.repeat == r]
            for f in sorted(g.fold.unique()):
                te_ids = g.loc[g.fold == f, "stay_id"].values
                tr = df.drop(index=te_ids).reset_index(); te = df.loc[te_ids].reset_index()
                p, _ = tp.inner_tune(lambda q, a, b: fit_pred(q, a, b, groups), tp.GRID["rf"], tr)
                for sid, s in zip(te["stay_id"], fit_pred(p, tr, te, groups)):
                    rows.append((r, f, sid, s))
        D = pd.DataFrame(rows, columns=["repeat", "fold", "stay_id", "p"])
        D.to_csv(os.path.join(out, f"abl_{name}.csv"), index=False)
        if name == "all_but_referral":
            M = D.merge(P[["repeat", "stay_id", "p_rf"]], on=["repeat", "stay_id"])
            dev = float(np.abs(M.p - M.p_rf).max())
            print(f"check vs main random forest: max |difference| = {dev:.2e}", flush=True)
            assert dev < 1e-9, "ablation set-up does not reproduce the main random forest"
        print("done", name, flush=True)
