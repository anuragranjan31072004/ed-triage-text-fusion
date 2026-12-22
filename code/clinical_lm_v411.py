"""
clinical_lm_v411.py - clinical language-model text baseline (Corrections_1, second round, Issue 4).

Step 1 (embed): each chief complaint is encoded with Bio_ClinicalBERT (Alsentzer et al., 2019;
huggingface id emilyalsentzer/Bio_ClinicalBERT). The embedding is the mean of the last hidden
layer over the complaint's tokens (attention-masked). A referral-free version removes the word
"transfer" before encoding, exactly as the referral-free TF-IDF model does.
The encoder is frozen and pretrained on other data, so embedding the whole cohort once leaks no
outcome information.

Step 2 (nested CV): on the same 10 x 5 patient-grouped outer folds as the main analysis
(oof_predictions.csv), each outer fold reruns the vital-sign models and model selection
(as refit_bootstrap_v411.fold) and adds an L2 logistic regression on standardised embeddings,
with C tuned on 4 inner grouped folds by log loss. Stacked fusion of the selected vital-sign model
with each text branch is fitted on the inner-fold predictions. The TF-IDF branch is refitted too
and must reproduce the saved predictions, which checks that the folds are identical.

Usage: python clinical_lm_v411.py <ed_dir> <hosp_dir> <results411> <out_dir>
Writes <out_dir>/clm_embeddings.npz and <out_dir>/clm_oof.csv
"""
import sys, os, importlib.util
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("rb", os.path.join(HERE, "refit_bootstrap_v411.py"))
rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)
tp = rb.tp
MODEL = "emilyalsentzer/Bio_ClinicalBERT"
REV = "refs/pr/16"   # safetensors weights from the Hugging Face conversion bot (SFconvertbot); avoids unpickling pytorch_model.bin
EMB_C = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.1, 1.0]


def embed(texts):
    import torch
    from transformers import AutoTokenizer, AutoModel
    torch.manual_seed(0); torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(MODEL); mdl = AutoModel.from_pretrained(MODEL, revision=REV, use_safetensors=True).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            b = tok(list(texts[i:i + 32]), padding=True, truncation=True, max_length=64, return_tensors="pt")
            h = mdl(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1)).numpy())
    return np.vstack(out)


def emb_fn(E):
    def fit_pred(C, a, b):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
        m.fit(E[a["row"].values], a["y"].values)
        return m.predict_proba(E[b["row"].values])[:, 1]
    return fit_pred


def fold(tr, te, EMB):
    S = rb.fold(tr, te)                       # vital-sign models, TF-IDF branches, stacking (as in the refit bootstrap)
    I = S.pop("_inner")
    y = tr["y"].values
    for name, E in EMB.items():
        fn = emb_fn(E)
        C, inner = tp.inner_tune(fn, EMB_C, tr)
        S[name] = fn(C, tr, te); I[name] = inner; S[name + "_C"] = np.full(len(te), C)
        F = lambda D: np.column_stack([tp.logit(D["best"]), tp.logit(D[name])])
        m = LogisticRegression(C=1.0, max_iter=2000).fit(F(I), y)
        S["stack_" + name] = m.predict_proba(F(S))[:, 1]
        S["fixed_" + name] = 0.7 * S["ens"] + 0.3 * S[name]
    return S


if __name__ == "__main__":
    ed, hosp, res, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    df = tp.build_cohort(ed, hosp).reset_index(drop=True)
    df["row"] = np.arange(len(df))
    f_npz = os.path.join(out, "clm_embeddings.npz")
    if not os.path.exists(f_npz):
        noref = df["text"].str.replace(r"\btransfer\b", " ", regex=True)
        np.savez(f_npz, stay_id=df["stay_id"].values, emb=embed(df["text"].tolist()), emb_noref=embed(noref.tolist()))
    Z = np.load(f_npz); assert (Z["stay_id"] == df["stay_id"].values).all()
    EMB = {"emb": Z["emb"], "emb_noref": Z["emb_noref"]}
    P = pd.read_csv(os.path.join(res, "oof_predictions.csv"))
    rows = []
    for r in sorted(P["repeat"].unique()):
        Pr = P[P["repeat"] == r]
        for k in sorted(Pr["fold"].unique()):
            te_ids = set(Pr.loc[Pr["fold"] == k, "stay_id"])
            te = df[df.stay_id.isin(te_ids)].reset_index(drop=True); tr = df[~df.stay_id.isin(te_ids)].reset_index(drop=True)
            S = fold(tr, te, EMB)
            o = pd.DataFrame({"repeat": r, "fold": k, "stay_id": te["stay_id"].values, "subject_id": te["subject_id"].values,
                              "y": te["y"].values, **{"p_" + n: v for n, v in S.items()}})
            rows.append(o)
        D = pd.concat(rows, ignore_index=True); D.to_csv(os.path.join(out, "clm_oof.csv"), index=False)
        chk = D[D.repeat == r].merge(Pr[["stay_id", "p_text", "p_best", "p_stack_best"]], on="stay_id", suffixes=("", "_saved"))
        dmax = max(np.abs(chk[c] - chk[c + "_saved"]).max() for c in ("p_text", "p_best", "p_stack_best"))
        print(f"repeat {r} done; max |refit - saved| for text/best/stacked = {dmax:.2e}", flush=True)
        assert dmax < 1e-8, "folds or pipeline differ from the main analysis"
