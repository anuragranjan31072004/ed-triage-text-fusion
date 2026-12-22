"""
triage_pipeline_v411.py - rebuilt pipeline for "Adding the Typed Chief Complaint
to Vital Signs at Emergency Triage" (IEEE Access, Draft 4.11: revision R5).
v4.11 adds, all inside the nested loop: a wider logistic-regression grid, the
nested-selected best vital-sign model (primary comparator), stacked fusion, learned
gating, early fusion, post-fusion calibration, a referral-term-free text model, ESI
plus vitals models, a physiological-only random forest and 90%-sensitivity cut-offs.

Rebuilt from the Methods section (Sec. III, Table 2). Patient-grouped nested
cross-validation: outer 5 folds x 10 repeats; inner 4 grouped folds choose
hyperparameters by log loss; Platt calibrators, reliability tables and Youden
cut-offs come from the same inner-fold predictions (training patients only).

Usage:
  python triage_pipeline_v410.py --ed <mimic-iv-ed-demo-2.2> --hosp <mimic-iv-clinical-database-demo-2.2> --out results
Outputs (in --out):
  cohort.json            cohort description (Sec. III-A)
  oof_predictions.csv    one row per visit x repeat: every model's score (p_*) and cut-off (t_*)
  fold_tables.json       per fold: reliability tables, branch-share terms
  shap_tab.csv           SHAP of the three vital-sign models (held-out visits; indicators added to parent)
  shap_words.csv         SHAP of single words in the text model (held-out visits)
"""
import argparse, os, json, re, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss
warnings.filterwarnings("ignore")

SEED = 2026
VIT = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain"]
DEMO = ["age", "male", "ambulance", "prior_ed_365d"]
NUM = VIT + DEMO
NICE = dict(temperature="Temperature", heartrate="Heart rate", resprate="Respiratory rate",
            o2sat="Oxygen saturation", sbp="Systolic BP", dbp="Diastolic BP", pain="Pain score",
            age="Age", male="Male sex", ambulance="Ambulance", prior_ed_365d="Prior ED visits")

# ------------------------------------------------------------------ data
def rd(base, *parts):
    for ext in (".csv.gz", ".csv"):
        p = os.path.join(base, *parts) + ext
        if os.path.exists(p):
            return pd.read_csv(p)
    raise FileNotFoundError(os.path.join(base, *parts))


def build_cohort(ed_dir, hosp_dir):
    ed = rd(ed_dir, "ed", "edstays"); tr = rd(ed_dir, "ed", "triage")
    pat = rd(hosp_dir, "hosp", "patients"); adm = rd(hosp_dir, "hosp", "admissions")
    icu = rd(hosp_dir, "icu", "icustays")
    df = ed.merge(tr.drop(columns=["subject_id"]), on="stay_id", how="left")
    df["intime"] = pd.to_datetime(df["intime"]); df["outtime"] = pd.to_datetime(df["outtime"])
    df = df.merge(pat[["subject_id", "anchor_age", "anchor_year", "dod"]], on="subject_id", how="left")
    df["age"] = df["anchor_age"] + (df["intime"].dt.year - df["anchor_year"])
    df["male"] = (df["gender"] == "M").astype(float)
    df["ambulance"] = (df["arrival_transport"] == "AMBULANCE").astype(float)
    df = df.sort_values(["subject_id", "intime"]).reset_index(drop=True)
    prior = []
    for _, g in df.groupby("subject_id", sort=False):
        t = g["intime"].values
        for i in range(len(t)):
            prior.append(int(((t[:i] < t[i]) & (t[:i] >= t[i] - np.timedelta64(365, "D"))).sum()))
    df["prior_ed_365d"] = prior
    # cleaning (Sec. III-B)
    df["temperature"] = np.where(df["temperature"] < 50, df["temperature"] * 9 / 5 + 32, df["temperature"])
    df["pain"] = pd.to_numeric(df["pain"], errors="coerce")
    df.loc[(df["pain"] < 0) | (df["pain"] > 10), "pain"] = np.nan
    df.loc[(df["dbp"] > 250) | (df["dbp"] < 10), "dbp"] = np.nan
    df.loc[(df["sbp"] > 300) | (df["sbp"] < 40), "sbp"] = np.nan
    # label: own admission had an ICU stay or in-hospital death
    icu_h = set(icu["hadm_id"].dropna().astype(int))
    died = set(adm.loc[adm["hospital_expire_flag"] == 1, "hadm_id"].astype(int))
    h = df["hadm_id"]
    df["icu"] = h.apply(lambda x: pd.notna(x) and int(x) in icu_h).astype(int)
    df["death"] = h.apply(lambda x: pd.notna(x) and int(x) in died).astype(int)
    df["y"] = ((df["icu"] == 1) | (df["death"] == 1)).astype(int)
    # ICU start within 24 h of ED arrival (sensitivity analysis)
    icu = icu.copy(); icu["intime"] = pd.to_datetime(icu["intime"])
    first_icu = icu.groupby("hadm_id")["intime"].min()
    st = df["hadm_id"].map(first_icu)
    df["icu_hours"] = (st - df["intime"]).dt.total_seconds() / 3600
    df["y_icu24"] = (((df["icu"] == 1) & (df["icu_hours"] <= 24)) | (df["death"] == 1)).astype(int)
    df["text"] = df["chiefcomplaint"].fillna("").str.lower()
    return df


def describe(df):
    return dict(visits=len(df), patients=int(df.subject_id.nunique()), critical=int(df.y.sum()),
                icu_only=int(((df.icu == 1) & (df.death == 0)).sum()),
                icu_and_death=int(((df.icu == 1) & (df.death == 1)).sum()),
                no_hadm=int(df.hadm_id.isna().sum()), esi_recorded=int(df.acuity.notna().sum()),
                male_patients=int(df.drop_duplicates("subject_id").male.sum()),
                mean_age=round(float(df.age.mean()), 1), sd_age=round(float(df.age.std()), 1),
                icu_median_hours=round(float(df.loc[df.icu == 1, "icu_hours"].median()), 1),
                icu_within_24h=int((df.icu_hours <= 24).sum()),
                missing={c: int(df[c].isna().sum()) for c in VIT})

# ------------------------------------------------------------------ features
def tab_matrix(tr, te, fe, miss=True, demo=True, esi=False):
    cols = list(VIT) + (DEMO if demo else []) + (["acuity"] if esi else [])
    A, B = tr[cols].copy(), te[cols].copy()
    if fe:
        for X in (A, B):
            X["shock"] = X["heartrate"] / X["sbp"]
            X["map"] = (X["sbp"] + 2 * X["dbp"]) / 3
            X["pp"] = X["sbp"] - X["dbp"]
    if esi:
        A["acuity_miss"] = A["acuity"].isna().astype(float); B["acuity_miss"] = B["acuity"].isna().astype(float)
    if miss:
        for c in VIT:
            A[c + "_miss"] = A[c].isna().astype(float); B[c + "_miss"] = B[c].isna().astype(float)
    med = A.median()
    return A.fillna(med).fillna(0), B.fillna(med).fillna(0)


GRID = {"lr": [0.0003, 0.001, 0.003, 0.01, 0.1, 1, 10], "rf": [1, 5, 10], "gb": [(50, 1), (50, 2), (100, 1), (100, 2)]}
TEXT_C = [0.1, 1, 10, 100]


class Tab:
    """A fitted tabular model with its preprocessing, so SHAP can be computed later."""
    def __init__(self, kind, p, tr, fe, miss=True, demo=True, esi=False):
        self.kind, self.fe, self.miss, self.demo, self.esi = kind, fe, miss, demo, esi
        A, _ = tab_matrix(tr, tr.iloc[:1], fe, miss, demo, esi)
        self.cols = list(A.columns); self.med = None
        if kind == "lr":
            self.mu, self.sd = A.values.mean(0), A.values.std(0).copy(); self.sd[self.sd == 0] = 1
            self.m = LogisticRegression(C=p, max_iter=2000)
        elif kind == "rf":
            self.m = RandomForestClassifier(n_estimators=200, min_samples_leaf=p, random_state=SEED, n_jobs=1)
        else:
            self.m = GradientBoostingClassifier(learning_rate=0.05, n_estimators=p[0], max_depth=p[1],
                                                random_state=SEED)
        self.m.fit(self._x(A.values), tr["y"].values)
        self.train_X = A

    def _x(self, X):
        return (X - self.mu) / self.sd if self.kind == "lr" else X

    def matrix(self, tr, te):
        return tab_matrix(tr, te, self.fe, self.miss, self.demo, self.esi)[1]

    def predict(self, X):
        return self.m.predict_proba(self._x(np.asarray(X, dtype=float)))[:, 1]


def fit_pred_tab(kind, p, tr, te, fe, miss=True, demo=True, esi=False):
    t = Tab(kind, p, tr, fe, miss, demo, esi)
    return t.predict(t.matrix(tr, te).values)


def fit_text(C, tr, drop_word=None):
    tt = tr["text"]
    if drop_word:
        tt = tt.str.replace(r"\b%s\b" % drop_word, " ", regex=True)
    v = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
    Xa = v.fit_transform(tt)
    m = LogisticRegression(C=C, max_iter=2000).fit(Xa, tr["y"].values)
    return v, m, Xa


def pred_text(vm, te, drop_word=None):
    v, m, _ = vm; ts = te["text"]
    if drop_word:
        ts = ts.str.replace(r"\b%s\b" % drop_word, " ", regex=True)
    return m.predict_proba(v.transform(ts))[:, 1]


def inner_tune(fn, grid, tr):
    """Inner 4 grouped folds; choose by log loss; return best param and its inner OOF scores."""
    gkf = GroupKFold(n_splits=4); best = None
    for p in grid:
        oof = np.zeros(len(tr))
        for a, b in gkf.split(tr, groups=tr["subject_id"]):
            oof[b] = fn(p, tr.iloc[a], tr.iloc[b])
        ll = log_loss(tr["y"], np.clip(oof, 1e-6, 1 - 1e-6))
        if best is None or ll < best[0]:
            best = (ll, p, oof)
    return best[1], best[2]

# ------------------------------------------------------------------ calibration / fusion
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def platt(inner, y):
    m = LogisticRegression(C=1e6, max_iter=2000).fit(logit(inner).reshape(-1, 1), y)
    return lambda p: m.predict_proba(logit(p).reshape(-1, 1))[:, 1]


def margin(p):
    return 2 * np.abs(p - 0.5)


def margin_fuse(pv, pt):
    w = margin(pt) / (margin(pv) + margin(pt) + 1e-9)
    return (1 - w) * pv + w * pt


def reliability_table(p, y):
    m = margin(p); right = ((p >= 0.5) == (y == 1)).astype(float)
    edges = np.quantile(m, [0, .25, .5, .75, 1.0]); edges[-1] += 1e-9; edges[0] -= 1e-9
    rate = np.array([right[(m >= edges[i]) & (m < edges[i + 1])].mean()
                     if ((m >= edges[i]) & (m < edges[i + 1])).any() else 0.5 for i in range(4)])
    return edges, rate


def rel_apply(tab, q):
    edges, rate = tab
    return rate[np.clip(np.searchsorted(edges, margin(q), side="right") - 1, 0, 3)]


def reliab_fuse(a, b, tv, tt):
    wa, wb = rel_apply(tv, a), rel_apply(tt, b)
    wt = wb / (wa + wb + 1e-9)
    return (1 - wt) * a + wt * b


def sens_cut(p, y, target):
    """Highest cut-off whose sensitivity on the inner-fold scores is at least `target`."""
    pos = np.sort(p[y == 1])[::-1]
    k = int(np.ceil(target * len(pos))) - 1
    return float(pos[min(max(k, 0), len(pos) - 1)])


def youden(p, y):
    best, bt = -2, 0.5
    for t in np.unique(p):
        pr = p >= t
        j = pr[y == 1].mean() + (~pr)[y == 0].mean() - 1
        if j > best: best, bt = j, t
    return bt

# ------------------------------------------------------------------ SHAP
def shap_tab(tab, tr, te, rng):
    import shap
    Xtr = tab.train_X; Xte = tab.matrix(tr, te)
    bg = Xtr.iloc[rng.choice(len(Xtr), min(100, len(Xtr)), replace=False)]
    if tab.kind == "lr":
        ex = shap.PermutationExplainer(lambda X: tab.predict(X), shap.maskers.Independent(bg.values, max_samples=100))
        sv = ex(Xte.values, max_evals=2 * Xte.shape[1] + 1, silent=True).values
    else:
        ex = shap.TreeExplainer(tab.m, data=bg.values, feature_perturbation="interventional",
                                model_output="probability")
        sv = ex.shap_values(Xte.values, check_additivity=False)
        if isinstance(sv, list): sv = sv[1]
        if sv.ndim == 3: sv = sv[:, :, 1]
    S = pd.DataFrame(sv, columns=Xte.columns)
    out = pd.DataFrame(index=S.index)
    for c in NUM:
        if c in S:
            out[c] = S[c] + (S[c + "_miss"] if c + "_miss" in S else 0)
    vals = te[NUM].reset_index(drop=True)
    return out, vals


def shap_words(vm, tr, te):
    v, m, Xa = vm
    Xt = v.transform(te["text"]).toarray()
    mean = np.asarray(Xa.mean(0)).ravel()
    coef = m.coef_.ravel(); names = v.get_feature_names_out()
    uni = np.array([" " not in n for n in names])
    rows = []
    for i in range(Xt.shape[0]):
        for j in np.where((Xt[i] > 0) & uni)[0]:
            rows.append((i, names[j], coef[j] * (Xt[i, j] - mean[j])))
    return rows

# ------------------------------------------------------------------ one outer fold
def outer_fold(tr, te, rng, do_shap=True):
    y = tr["y"].values
    S, I, T, P = {}, {}, {}, {}
    variants = [("lr", False), ("rf", False), ("gb", False), ("lr", True), ("rf", True), ("gb", True)]
    for kind, fe in variants:
        k = kind + ("_fe" if fe else "")
        p, inner = inner_tune(lambda q, a, b: fit_pred_tab(kind, q, a, b, fe), GRID[kind], tr)
        P[k] = p; I[k] = inner
        tab = Tab(kind, p, tr, fe); S[k] = tab.predict(tab.matrix(tr, te).values)
        if do_shap and not fe:
            P[k + "_shap"] = shap_tab(tab, tr, te, rng)
    # ablation variants (Table 6)
    for kind in ("lr", "rf", "gb"):
        p, inner = inner_tune(lambda q, a, b: fit_pred_tab(kind, q, a, b, True, miss=False), GRID[kind], tr)
        S[kind + "_fe_nomiss"] = fit_pred_tab(kind, p, tr, te, True, miss=False); I[kind + "_fe_nomiss"] = inner
    for kind in ("rf", "gb"):
        p, inner = inner_tune(lambda q, a, b: fit_pred_tab(kind, q, a, b, True, demo=False), GRID[kind], tr)
        S[kind + "_fe_nodemo"] = fit_pred_tab(kind, p, tr, te, True, demo=False); I[kind + "_fe_nodemo"] = inner
    # text branch
    C, inner = inner_tune(lambda q, a, b: pred_text(fit_text(q, a), b), TEXT_C, tr)
    vm = fit_text(C, tr); S["text"] = pred_text(vm, te); I["text"] = inner
    vm2 = fit_text(C, tr, "transfer"); S["text_notr"] = pred_text(vm2, te, "transfer")
    I["text_notr"] = pred_text(vm2, tr, "transfer")
    words = shap_words(vm, tr, te) if do_shap else []
    for D in (S, I):
        D["ens"] = (D["rf_fe"] + D["gb_fe"]) / 2
        D["ens_nomiss"] = (D["rf_fe_nomiss"] + D["gb_fe_nomiss"]) / 2
        D["ens_nodemo"] = (D["rf_fe_nodemo"] + D["gb_fe_nodemo"]) / 2
    cv, ct = platt(I["ens"], y), platt(I["text"], y)
    tv, tt = reliability_table(cv(I["ens"]), y), reliability_table(ct(I["text"]), y)
    for D in (S, I):
        D["ens_cal"], D["text_cal"] = cv(D["ens"]), ct(D["text"])
        D["fixed_raw"] = 0.7 * D["ens"] + 0.3 * D["text"]
        D["fixed_cal"] = 0.7 * D["ens_cal"] + 0.3 * D["text_cal"]
        D["margin_raw"] = margin_fuse(D["ens"], D["text"])
        D["margin_cal"] = margin_fuse(D["ens_cal"], D["text_cal"])
        D["reliab_cal"] = reliab_fuse(D["ens_cal"], D["text_cal"], tv, tt)
        for w in (0.8, 0.5):
            D[f"fixed_{w}"] = w * D["ens"] + (1 - w) * D["text"]
        D["fixed_nomiss"] = 0.7 * D["ens_nomiss"] + 0.3 * D["text"]
        D["fixed_notr"] = 0.7 * D["ens"] + 0.3 * D["text_notr"]
    # ---------------- v4.11 additions (R5), all fitted on training patients only ----------
    VKEYS = ["lr", "rf", "gb", "lr_fe", "rf_fe", "gb_fe"]
    ll = {k: log_loss(y, np.clip(I[k], 1e-6, 1 - 1e-6)) for k in VKEYS}
    kbest = min(ll, key=ll.get); P["best_choice"] = kbest
    S["best"], I["best"] = S[kbest], I[kbest]
    # referral-free text model, tuned on its own (prespecified analysis)
    Cn, inner_n = inner_tune(lambda q, a, b: pred_text(fit_text(q, a, "transfer"), b, "transfer"), TEXT_C, tr)
    S["text_noref"] = pred_text(fit_text(Cn, tr, "transfer"), te, "transfer"); I["text_noref"] = inner_n
    # ESI plus vitals (plain random forest with ESI as an input) and physiological-only forest
    p, inner = inner_tune(lambda q, a, b: fit_pred_tab("rf", q, a, b, False, esi=True), GRID["rf"], tr)
    S["rf_esi"] = fit_pred_tab("rf", p, tr, te, False, esi=True); I["rf_esi"] = inner
    p, inner = inner_tune(lambda q, a, b: fit_pred_tab("rf", q, a, b, False, demo=False), GRID["rf"], tr)
    S["rf_phys"] = fit_pred_tab("rf", p, tr, te, False, demo=False); I["rf_phys"] = inner
    # stacked fusion and learned gating: logistic regression on the branch logits,
    # fitted to the inner out-of-fold predictions
    def stack(kv, kt, gate=False):
        def feats(D):
            lv, lt = logit(D[kv]), logit(D[kt])
            F = [lv, lt] + ([margin(D[kv]) * lv, margin(D[kt]) * lt] if gate else [])
            return np.column_stack(F)
        m = LogisticRegression(C=1.0, max_iter=2000).fit(feats(I), y)
        return m.predict_proba(feats(S))[:, 1], m.predict_proba(feats(I))[:, 1], m.coef_.ravel().tolist()
    for name, kv, kt, gate in (("stack_best", "best", "text", False), ("stack_ens", "ens", "text", False),
                               ("stack_best_noref", "best", "text_noref", False),
                               ("gate_best", "best", "text", True), ("stack_esi", "rf_esi", "text", False)):
        S[name], I[name], P[name + "_coef"] = stack(kv, kt, gate)
    # early fusion: one ridge logistic regression on standardised vitals and TF-IDF features
    from scipy.sparse import hstack, csr_matrix
    def early(Cq, a, b):
        A, Bm = tab_matrix(a, b, False)
        mu, sd = A.values.mean(0), A.values.std(0); sd[sd == 0] = 1
        v = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
        Xa = hstack([csr_matrix((A.values - mu) / sd), v.fit_transform(a["text"])]).tocsr()
        Xb = hstack([csr_matrix((Bm.values - mu) / sd), v.transform(b["text"])]).tocsr()
        return LogisticRegression(C=Cq, max_iter=4000).fit(Xa, a["y"].values).predict_proba(Xb)[:, 1]
    Ce, inner = inner_tune(early, [0.003, 0.01, 0.03, 0.1, 1, 10], tr)
    S["early"] = early(Ce, tr, te); I["early"] = inner
    # post-fusion calibration of the fixed blend (Platt on its inner scores)
    pc = platt(I["fixed_raw"], y); S["fixed_post"], I["fixed_post"] = pc(S["fixed_raw"]), pc(I["fixed_raw"])
    for k in S:
        T[k] = youden(I[k], y)
    T90 = {k: sens_cut(I[k], y, 0.90) for k in S}
    meta = dict(rel_v=[tv[0].tolist(), tv[1].tolist()], rel_t=[tt[0].tolist(), tt[1].tolist()],
                ens_train_mean=float(I["ens"].mean()), text_train_mean=float(I["text"].mean()),
                params={k: (v if not isinstance(v, tuple) else list(v)) for k, v in P.items()
                        if not k.endswith("_shap")})
    shp = {k[:-5]: v for k, v in P.items() if k.endswith("_shap")}
    meta["T90"] = T90
    return S, T, meta, shp, words


def run(df, repeats=10, out="results", do_shap=True):
    os.makedirs(out, exist_ok=True)
    rows, metas, shrows, wrows = [], [], [], []
    pats = df["subject_id"].unique()
    for r in range(repeats):
        rng = np.random.default_rng(SEED + r)
        perm = dict(zip(pats, rng.permutation(len(pats))))
        g = df["subject_id"].map(perm).values
        for f, (a, b) in enumerate(GroupKFold(n_splits=5).split(df, groups=g)):
            tr, te = df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)
            S, T, meta, shp, words = outer_fold(tr, te, rng, do_shap)
            meta.update(repeat=r, fold=f); metas.append(meta)
            base = te[["subject_id", "stay_id", "y"]].copy(); base["repeat"] = r; base["fold"] = f
            for k, v in S.items():
                base["p_" + k] = v; base["t_" + k] = T[k]; base["t90_" + k] = meta["T90"][k]
            rows.append(base)
            for k, (sv, vals) in shp.items():
                for c in sv.columns:
                    shrows.append(pd.DataFrame(dict(repeat=r, fold=f, model=k, input=NICE[c],
                                                    stay_id=te["stay_id"].values,
                                                    subject_id=te["subject_id"].values,
                                                    value=vals[c].values, shap=sv[c].values)))
            for i, w, s in words:
                wrows.append((r, f, int(te["stay_id"].iloc[i]), int(te["subject_id"].iloc[i]), w, s))
            print(f"repeat {r} fold {f} done", flush=True)
    pd.concat(rows, ignore_index=True).to_csv(os.path.join(out, "oof_predictions.csv"), index=False)
    json.dump(metas, open(os.path.join(out, "fold_tables.json"), "w"))
    if shrows:
        pd.concat(shrows, ignore_index=True).to_csv(os.path.join(out, "shap_tab.csv"), index=False)
        pd.DataFrame(wrows, columns=["repeat", "fold", "stay_id", "subject_id", "word", "shap"]).to_csv(
            os.path.join(out, "shap_words.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ed", required=True); ap.add_argument("--hosp", required=True)
    ap.add_argument("--out", default="results"); ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--no-shap", action="store_true")
    a = ap.parse_args()
    df = build_cohort(a.ed, a.hosp)
    os.makedirs(a.out, exist_ok=True)
    df.drop(columns=["text"]).to_csv(os.path.join(a.out, "cohort_visits.csv"), index=False)
    json.dump(describe(df), open(os.path.join(a.out, "cohort.json"), "w"), indent=1)
    print(json.dumps(describe(df), indent=1))
    run(df, a.repeats, a.out, not a.no_shap)
