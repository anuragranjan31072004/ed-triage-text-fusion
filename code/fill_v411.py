"""
fill_v411.py - fills every result-dependent number and table of Draft 4.11 from the
result files, and stops if a sentence's wording no longer matches the numbers.

Usage: python fill_v411.py <results411> <template.tex> <out.tex> <supp_template.tex> <supp_out.tex>
"""
import sys, json, re, collections
import numpy as np

RES, TPL, OUT, STPL, SOUT = sys.argv[1:6]
N = json.load(open(f"{RES}/all_numbers.json"))
R5 = json.load(open(f"{RES}/r5_numbers.json"))
FT = json.load(open(f"{RES}/fold_tables.json"))

def f(x, nd=3):
    if abs(x) < 0.5 * 10 ** -nd: return "0." + "0" * nd
    s = f"{x:.{nd}f}"; return s.replace("-", "$-$") if x < 0 else s
def sg(x, nd=3):
    if abs(x) < 0.5 * 10 ** -nd: return "0." + "0" * nd
    return ("$+$" if x > 0 else "$-$") + f"{abs(x):.{nd}f}"
def ci(a, b): return f"{f(a)}, {f(b)}"
def rng(c): return f"{f(c[0])}--{f(c[1])}"
def excl0(lo, hi): return lo > 0 or hi < 0

S = {d["key"]: d for d in R5["strategies"]}
rb = R5["refit"]; prim = rb["primary: stacked(best+text) - best, AUROC"]
T = {}
# ---------------- abstract ----------------
T["ab_best"], T["ab_stack"] = f(S["p_best"]["AUROC"]), f(S["p_stack_best"]["AUROC"])
T["ab_rd"], T["ab_rlo"], T["ab_rhi"] = sg(prim["mean"]), f(prim["lo"]), f(prim["hi"])
T["ab_mdd"] = f(R5["mdd_auroc"], 2)
T["ab_esi"] = sg(R5["esi_models"]["d_auroc"][0])
T["ab_noref"] = sg(R5["noref"]["d_best_auroc"][0])
assert not excl0(prim["lo"], prim["hi"]), "primary refit CI excludes zero: abstract wording wrong"
assert abs(prim["mean"]) < 0.01, "refit distribution no longer centred on zero: abstract wording wrong"
# co-primary against the plain random forest
crf = R5["coprimary_rf_fixedpred"]["auroc"]; crr = R5["coprimary_refit"]["stacked - random forest"]
T["crf_fd"], T["crf_flo"], T["crf_fhi"] = sg(crf[0]), f(crf[1]), f(crf[2])
T["crf_rlo"], T["crf_rhi"] = f(crr["lo"]), f(crr["hi"])
assert not excl0(crf[1], crf[2]) and not excl0(crr["lo"], crr["hi"])
srf = R5["selected_minus_rf_fixedpred"]; T["selrf_d"], T["selrf_lo"], T["selrf_hi"] = sg(srf[0]), f(srf[1]), f(srf[2])
assert srf[2] < 0, "selected model no longer clearly weaker than the random forest: revise 'weaker' and 'upper bound'"
cph = [R5["coprimary_refit"][k]["p_holm"] for k in ("stacked - best", "stacked - random forest")]
assert min(cph) >= 0.05
T["cp_holm_phrase"] = (f"adjusted $p = {cph[0]:.2f}$ for each" if f"{cph[0]:.2f}" == f"{cph[1]:.2f}"
                       else f"adjusted $p = {cph[0]:.2f}$ and ${cph[1]:.2f}$")
mcv = R5["refit_mc"]
T["mc_max"] = f(max(max(mcv[k]["mcse_lo"], mcv[k]["mcse_hi"]) for k in ("stacked - best", "stacked - random forest")), 3)
assert not excl0(*R5["esi_models"]["d_auroc"][1:]), "ESI+text CI excludes zero"
# ---------------- methods ----------------
fa = N["fold_avg_auroc"]
T["fold_fixed"], T["fold_rf"], T["fold_ens"] = f(fa["p_fixed_raw"]), f(fa["p_rf"]), f(fa["p_ens"])
T["rb_B"] = f"{R5['refit_B']:,}"
T["perm_n"] = f"{R5['perm_refit']['n']:,}"
# ---------------- primary ----------------
sel = collections.Counter(x["params"]["best_choice"] for x in FT)
for k in ("rf", "rf_fe", "gb", "gb_fe", "lr_fe"): T["sel_" + k] = str(sel.get(k, 0))
assert sum(sel.values()) == 50 and set(sel) <= {"rf", "rf_fe", "gb", "gb_fe", "lr_fe"}, sel
T["best_auc"], T["rf_auc"], T["stack_auc"] = f(S["p_best"]["AUROC"]), f(S["p_rf"]["AUROC"]), f(S["p_stack_best"]["AUROC"])
assert S["p_best"]["AUROC"] < S["p_rf"]["AUROC"]
pf = R5["primary_fixedpred"]["auroc"]
T["p_fd"], T["p_flo"], T["p_fhi"] = sg(pf[0]), f(pf[1]), f(pf[2])
T["p_rd"], T["p_rlo"], T["p_rhi"] = sg(prim["mean"]), f(prim["lo"]), f(prim["hi"])
assert not excl0(pf[1], pf[2])
T["p_se"], T["mdd"] = f(prim["se"]), f(R5["mdd_auroc"], 2)
c = np.array([x["params"]["stack_best_coef"] for x in FT]).mean(0)
T["coef_v"], T["coef_t"] = f"{c[0]:.2f}", f"{c[1]:.2f}"
for nm in ("linked", "icu24"):
    assert not excl0(*R5["coprimary"][nm]["d_auroc"][1:]), nm
assert not excl0(*R5["complete_vitals"]["d_auroc"][1:])
# ---------------- strategies ----------------
fused = ["p_fixed_raw", "p_fixed_post", "p_stack_best", "p_stack_ens", "p_gate_best", "p_early", "p_margin_cal", "p_reliab_cal"]
T["strat_min"] = f(min(S[k]["AUROC"] for k in fused)); T["strat_max"] = f(max(S[k]["AUROC"] for k in fused))
for k in ("p_stack_best", "p_stack_ens", "p_gate_best", "p_early", "p_margin_cal", "p_reliab_cal"):
    assert not excl0(*S[k]["d_best_auroc"][1:]), k
for k in ("p_fixed_raw", "p_fixed_post"):
    assert excl0(*S[k]["d_best_auroc"][1:]), k
fx = S["p_fixed_raw"]["d_best_auroc"]; T["fx_d"], T["fx_lo"], T["fx_hi"] = sg(fx[0]), f(fx[1]), f(fx[2])
fr = rb["fixed - best, AUROC"]; T["fx_rd"], T["fx_rlo"], T["fx_rhi"] = sg(fr["mean"]), f(fr["lo"]), f(fr["hi"])
T["fx_refit_phrase"] = "included zero" if not excl0(fr["lo"], fr["hi"]) else "still excluded zero"
assert not excl0(fr["lo"], fr["hi"]), "fixed blend survives refitting: abstract and IV-B wording wrong"
frf = rb["fixed - random forest, AUROC"]; T["fxrf_rd"], T["fxrf_rlo"], T["fxrf_rhi"] = sg(frf["mean"]), f(frf["lo"]), f(frf["hi"])
assert not excl0(frf["lo"], frf["hi"])
holm = [v["p_holm"] for k, v in rb.items() if "p_holm" in v]
T["holm_min"] = f(min(holm), 2); assert min(holm) >= 0.05, "a refit comparison survives Holm"
T["holm_n"] = {10: "ten", 11: "eleven", 9: "nine", 12: "twelve"}.get(len(holm), str(len(holm)))
T["holm_phrase"] = ("Holm-adjusted $p = 1.00$ for each" if min(holm) >= 0.995 else
                    f"no comparison remained significant after Holm adjustment (smallest adjusted $p = {min(holm):.2f}$)")
T["prev_pct"] = f"{100 * N['table9']['cohort_prev']:.1f}"
T["nap_best"], T["nap_stack"] = f(S["p_best"]["nAP"]), f(S["p_stack_best"]["nAP"])
T["gate_auc"] = f(S["p_gate_best"]["AUROC"]); assert S["p_gate_best"]["AUROC"] <= S["p_stack_best"]["AUROC"] + 0.002
# ---------------- text signal ----------------
T["text_auc"] = f(S["p_text"]["AUROC"]); T["noref_text"] = f(R5["noref"]["text"])
# R5 follow-up: text alone, AP of the primary comparison, and the referral check on linked visits
ta = R5["text_alone"]; T["ta_auc"], T["ta_lo"], T["ta_hi"] = f(ta["text"]), f(ta["text_ci"][0]), f(ta["text_ci"][1])
assert ta["text_ci"][0] > 0.5, "text alone no longer above chance: revise 'discriminated above chance'"
pap = R5["primary_fixedpred"]["ap"]; T["pap_d"], T["pap_lo"], T["pap_hi"] = sg(pap[0]), f(pap[1]), f(pap[2])
rap = R5["refit"]["stacked(best+text) - best, AP"]
assert excl0(pap[1], pap[2]) and not excl0(rap["lo"], rap["hi"]), "AP sentence in abstract wrong"
tcn = R5["transfer_counts"]; tl = R5["transfer_linked"]
assert tcn["n_transfer_unlinked"] == 0, "some 'transfer' visits are unlinked: revise 'All ... were linked'"
T["tc_n"], T["tc_crit"] = str(tcn["linked_transfer_n"]), str(tcn["linked_transfer_crit"])
T["to_n"], T["to_crit"] = str(tcn["linked_other_n"]), str(tcn["linked_other_crit"])
T["tc_rate"] = f"{100*tcn['linked_transfer_crit']/tcn['linked_transfer_n']:.0f}\\%"
T["to_rate"] = f"{100*tcn['linked_other_crit']/tcn['linked_other_n']:.0f}\\%"
T["tl_n"] = str(tl["n"]); T["tl_text"], T["tl_textn"] = f(tl["text"]), f(tl["text_noref"])
T["tl_d"], T["tl_lo"], T["tl_hi"] = sg(tl["d_stack"][0]), f(tl["d_stack"][1]), f(tl["d_stack"][2])
T["tl_dn"], T["tl_nlo"], T["tl_nhi"] = sg(tl["d_stack_noref"][0]), f(tl["d_stack_noref"][1]), f(tl["d_stack_noref"][2])
assert tl["d_stack_noref"][0] < tl["d_stack"][0] and tl["text_noref"] < tl["text"], "linked-visit referral check no longer agrees"
nrr = R5["refit"]["stacked(best+text, no 'transfer') - best, AUROC"]
assert nrr["mean"] < 0 and not excl0(nrr["lo"], nrr["hi"])
nr = R5["noref"]["d_best_auroc"]; T["noref_d"], T["noref_lo"], T["noref_hi"] = sg(nr[0]), f(nr[1]), f(nr[2])
nrr = rb["stacked(best+text, no 'transfer') - best, AUROC"]
T["noref_rd"], T["noref_rlo"], T["noref_rhi"] = sg(nrr["mean"]), f(nrr["lo"]), f(nrr["hi"])
assert nr[0] < pf[0]
pr = R5["perm_refit"]
assert pr.get("base") == "best", "permutation control must blend with the selected model (Sec. III-H wording)"
T["perm_null"], T["perm_real"] = sg(pr["null_mean_auroc"]), sg(pr["real_d_auroc"])
T["perm_p"], T["perm_pap"] = f(pr["p_auroc"]), f(pr["p_ap"])
assert pr["p_auroc"] < 0.05, "text no longer beats permuted labels: revise the 'not chance' wording"
def pphrase(J, key="auroc"):
    n, k = J["n"], J[f"n_exceed_{key}"]
    if k == 0:
        return f"$p = 1/{n+1}$ (no permutation of {n} reached the observed gain)"
    return f"$p = {1+k}/{n+1}$ ({k} of {n} permutations reached the observed gain)"
def pshort(J, key="auroc"):
    n, k = J["n"], J[f"n_exceed_{key}"]
    return f"{1+k}/{n+1}"
assert pr["n_exceed_auroc"] == pr["n_exceed_ap"] == 0, "AP control differs from AUROC: revise 'the AP result was the same'"
T["perm_p_phrase"] = pphrase(pr)
sw = pr["sweep"]; ok = all(v["p"] < 0.05 for v in sw.values())
assert abs(sw["0.7"]["real"] - pr["real_d_auroc"]) < 1e-9
T["sweep_phrase"] = ("Scored with the same permutations at vitals weights of 0.5, 0.6, 0.8 and 0.9, the real text "
    "model's gain also exceeded every permuted gain (" + ", ".join(f"{float(w):.1f}: {sg(v['real'])}" for w, v in sorted(sw.items())) + ")."
    if all(v["n_exceed"] == 0 for v in sw.values()) else
    "Scored at vitals weights from 0.5 to 0.9, the one-sided $p$ ranged from " + f(min(v['p'] for v in sw.values())) + " to " + f(max(v['p'] for v in sw.values())) + ".")
assert ok, "sweep: some weight no longer significant; revise wording"
pn = R5["perm_refit_noref"]; assert pn is not None and pn["text"] == "p_text_noref"
T["pn_real"], T["pn_null"], T["pn_phrase"] = sg(pn["real_d_auroc"]), sg(pn["null_mean_auroc"]), pphrase(pn)
T["pn_n"] = str(pn["n"])
assert pn["n_exceed_auroc"] == 0, "abstract says no permutation reached the referral-free gain"
PB = R5["perm_blends"]
for nm, key, J in (("pb", "text", pr), ("pbn", "noref", pn)):
    d = PB["0.7"][key]; T[f"{nm}_d"], T[f"{nm}_lo"], T[f"{nm}_hi"] = sg(d[0]), f(d[1]), f(d[2])
    assert abs(d[0] - J["real_d_auroc"]) < 1e-9, "blend gain differs from the permutation run's real gain"
    assert d[1] < 0.0005, "a blend interval no longer reaches zero: revise 'Both blend intervals reach zero'"
    for w, v in J["sweep"].items(): assert abs(PB[w][key][0] - v["real"]) < 1e-9
assert abs(PB["0.7"]["text"][1]) < 0.0005 and PB["0.7"]["noref"][1] < -0.0005, "revise 'touches zero ... includes it'"
sec = {k: v for k, v in rb.items() if "p" in v and not k.startswith("primary") and k != "stacked(best+text) - random forest, AUROC"}
T["sec_minp"] = f(min(v["p"] for v in sec.values()), 2); assert min(v["p"] for v in sec.values()) >= 0.05
T["holm_n"] = {9: "nine", 10: "ten", 8: "eight"}.get(len(sec), str(len(sec)))
S10 = []
for w in sorted(PB, key=float):
    rt, rn = PB[w]["text"], PB[w]["noref"]; st, sn = pr["sweep"][w], pn["sweep"][w]
    S10.append(f"{float(w):.1f} & {sg(rt[0])} ({ci(rt[1], rt[2])}) & {sg(st['null_mean'])} & {st['n_exceed']} of {pr['n']} ({1+st['n_exceed']}/{pr['n']+1}) & "
               f"{sg(rn[0])} ({ci(rn[1], rn[2])}) & {sg(sn['null_mean'])} & {sn['n_exceed']} of {pn['n']} ({1+sn['n_exceed']}/{pn['n']+1})\\\\")
S10 = "\n".join(S10)
NM = {"primary: stacked(best+text) - best, AUROC": ("Stacked $-$ selected", "AUROC", "co-primary"),
      "stacked(best+text) - random forest, AUROC": ("Stacked $-$ random forest", "AUROC", "co-primary"),
      "stacked(best+text) - best, AP": ("Stacked $-$ selected", "AP", "secondary"),
      "fixed - best, AUROC": ("Fixed blend $-$ selected", "AUROC", "secondary"),
      "fixed - best, AP": ("Fixed blend $-$ selected", "AP", "secondary"),
      "fixed - ensemble, AUROC": ("Fixed blend $-$ vitals ensemble", "AUROC", "secondary"),
      "fixed - ensemble, AP": ("Fixed blend $-$ vitals ensemble", "AP", "secondary"),
      "fixed - random forest, AUROC": ("Fixed blend $-$ random forest", "AUROC", "secondary"),
      "fixed - random forest, AP": ("Fixed blend $-$ random forest", "AP", "secondary"),
      "stacked(best+text, no 'transfer') - best, AUROC": ("Referral-free stacked $-$ selected", "AUROC", "secondary"),
      "stacked(best+text, no 'transfer') - best, AP": ("Referral-free stacked $-$ selected", "AP", "secondary")}
assert set(NM) == set(rb), set(rb) ^ set(NM)
CPH = {"primary: stacked(best+text) - best, AUROC": R5["coprimary_refit"]["stacked - best"]["p_holm"],
       "stacked(best+text) - random forest, AUROC": R5["coprimary_refit"]["stacked - random forest"]["p_holm"]}
S11 = []
for k in NM:
    v = rb[k]; lab, met, fam = NM[k]
    S11.append(f"{lab} & {met} & {fam} & {sg(v['mean'])} & {ci(v['lo'], v['hi'])} & {f(v['p'], 2)} & {f(CPH[k], 2) if k in CPH else '--'}\\\\")
S11 = "\n".join(S11)
assert sum(1 for k in NM if NM[k][2] == "secondary") == len(sec)
T["nt_lo"], T["nt_hi"] = f(R5["text_alone"]["text_noref_ci"][0]), f(R5["text_alone"]["text_noref_ci"][1])
assert R5["text_alone"]["text_noref_ci"][0] > 0.5, "referral-free text no longer above chance: revise Discussion/Conclusion"
ph = R5["physiology"]["d_auroc"]; T["phys_d"], T["phys_lo"], T["phys_hi"] = sg(ph[0]), f(ph[1]), f(ph[2])
cv = R5["complete_vitals"]; T["cv_n"], T["cv_e"] = str(cv["n"]), str(cv["events"])
T["cv_d"], T["cv_lo"], T["cv_hi"] = sg(cv["d_auroc"][0]), f(cv["d_auroc"][1]), f(cv["d_auroc"][2])
sp = N["shap_spearman"]; T["sp_rfgb"], T["sp_lrrf"], T["sp_lrgb"] = f(sp["rf_gb"], 2), f(sp["lr_rf"], 2), f(sp["lr_gb"], 2)
imp = N["shap_importance"]
T["shap_prior_rf"], T["shap_prior_gb"] = f(imp["rf"]["Prior ED visits"]), f(imp["gb"]["Prior ED visits"])
T["shap_pain_rf"], T["shap_pain_gb"] = f(imp["rf"]["Pain score"]), f(imp["gb"]["Pain score"])
T["top3_rf"], T["top3_gb"] = str(N["prior_top3_folds"]["rf"]), str(N["prior_top3_folds"]["gb"])
for m in ("rf", "gb"):
    order = sorted(imp[m], key=imp[m].get, reverse=True)
    assert order[0] == "Prior ED visits" and order[1] == "Pain score", (m, order[:3])
ws = {**N["word_shap"]["negative"], **N["word_shap"]["positive"]}
top = sorted(ws, key=ws.get, reverse=True); low = sorted(ws, key=ws.get)
assert top[:3] == ["transfer", "chest", "dyspnea"] and low[:2] == ["dizziness", "eval"], (top[:3], low[:2])
# ---------------- ESI ----------------
e = N["esi"]; T["esi_auc"], T["esi_fx"] = f(e["auroc"]), f(e["fused"])
em = R5["esi_models"]; T["esi_rf"] = f(em["rf_esi"])
T["esi_d"], T["esi_lo"], T["esi_hi"] = sg(em["d_auroc"][0]), f(em["d_auroc"][1]), f(em["d_auroc"][2])
T["esi_dap"], T["esi_aplo"], T["esi_aphi"] = sg(em["d_ap"][0]), f(em["d_ap"][1]), f(em["d_ap"][2])
# ---------------- calibration ----------------
T["slope_fx"], T["slope_rel"] = f"{S['p_fixed_raw']['slope']:.2f}", f"{S['p_reliab_cal']['slope']:.2f}"
T["slope_post"], T["slope_stack"] = f"{S['p_fixed_post']['slope']:.2f}", f"{S['p_stack_best']['slope']:.2f}"
assert S["p_fixed_raw"]["slope"] > 1.2 and abs(S["p_fixed_post"]["AUROC"] - S["p_fixed_raw"]["AUROC"]) < 0.005
# ---------------- thresholds and decision curve ----------------
th = R5["thresholds"]["Stacked fusion"]
T["th_s_y_sens"], T["th_s_y_spec"] = f(th["youden"]["sens"]), f(th["youden"]["spec"])
T["th_miss_pct"] = f"{100 * (1 - th['youden']['sens']):.0f}"
T["th_s_9_sens"], T["th_s_9_spec"] = f(th["sens90"]["sens"]), f(th["sens90"]["spec"])
T["th_s_9_alerts"] = f"{th['sens90']['alerts_per_1000']:.0f}"
d3 = R5["dca_summary"]
T["nb_best"], T["nb_stack"], T["nb_all"] = f(d3["Best vital-sign model"]["0.3"]), f(d3["Stacked fusion"]["0.3"]), f(d3["Treat all"]["0.3"])

# ---------------- tables ----------------
TB = {}
rows = []
def r3(lab, ev_n, comp, fus, da, dp):
    rows.append(f"{lab} & {ev_n} & {f(comp)} & {f(fus)} & {sg(da[0])} ({ci(da[1], da[2])}) & {sg(dp[0])} ({ci(dp[1], dp[2])}) & --\\\\")
def r3r(lab, comp, fus, a_, p_, holm=None):
    pv = f(a_['p'], 2) + (f" (Holm {f(holm, 2)})" if holm is not None else "")
    rows.append(f"{lab} & 72/222 & {f(comp)} & {f(fus)} & {sg(a_['mean'])} ({ci(a_['lo'], a_['hi'])}) & {sg(p_['mean'])} ({ci(p_['lo'], p_['hi'])}) & {pv}\\\\")
rp = R5["refit_point"]; B = R5["refit_B"]
r3("Co-primary: stacked $-$ selected", "72/222", S["p_best"]["AUROC"], S["p_stack_best"]["AUROC"],
   R5["primary_fixedpred"]["auroc"], R5["primary_fixedpred"]["ap"])
r3("Co-primary: stacked $-$ RF", "72/222", S["p_rf"]["AUROC"], S["p_stack_best"]["AUROC"],
   R5["coprimary_rf_fixedpred"]["auroc"], R5["coprimary_rf_fixedpred"]["ap"])
rows.append(r"\midrule")
r3r(f"Stacked $-$ selected, refit ($B={B}$)", rp["best"], rp["stack_best"], prim, rb["stacked(best+text) - best, AP"],
    R5["coprimary_refit"]["stacked - best"]["p_holm"])
r3r(f"Stacked $-$ RF, refit", rp["rf"], rp["stack_best"], R5["coprimary_refit"]["stacked - random forest"],
    R5["coprimary_refit_ap"]["stacked - random forest"], R5["coprimary_refit"]["stacked - random forest"]["p_holm"])
assert abs(prim["p"] - R5["coprimary_refit"]["stacked - best"]["p"]) < 1e-9
r3r(f"Fixed blend $-$ selected, refit", rp["best"], rp["fixed_raw"], rb["fixed - best, AUROC"], rb["fixed - best, AP"])
r3r(f"Fixed blend $-$ RF, refit", rp["rf"], rp["fixed_raw"], rb["fixed - random forest, AUROC"], rb["fixed - random forest, AP"])
rows.append(r"\midrule")
for lab, key in (("Linked visits only", "linked"), ("ICU within 24 h, or death", "icu24"), ("Complete vital signs", "cv")):
    src = R5["coprimary"][key] if key != "cv" else R5["complete_vitals"]
    r3(lab + " (vs. selected)", f"{src['events']}/{src['n']}", src["best"], src["stack"], src["d_auroc"], src["d_ap"])
rows.append(r"\midrule")
rows.append(r"\multicolumn{7}{@{}p{0.97\textwidth}@{}}{\footnotesize Linked visits: the 172 visits with a matched hospital admission record. Fixed blend: 0.7 $\times$ vitals ensemble $+$ 0.3 $\times$ text. Refit rows: the AUROC columns and $\Delta$ values are bootstrap means; $p$ is the two-sided bootstrap $p$ for $\Delta$AUROC, unadjusted, with the Holm-adjusted value (co-primary pair only) in parentheses (all refit $p$ values in Table~S11). "
            f"Minimum detectable AUROC difference (80\\% power, two-sided 5\\%): {f(R5['mdd_auroc'])} (refit); {f(R5['mdd_auroc_fixedpred'])} (fixed-prediction). "
            "Monte Carlo SE of the refit $\\Delta$AUROC endpoints (lower, upper): "
            + "; ".join(f"{lab} {f(mcv[k]['mcse_lo'])}, {f(mcv[k]['mcse_hi'])}" for lab, k in
                        (("stacked $-$ selected", "stacked - best"), ("stacked $-$ RF", "stacked - random forest"),
                         ("fixed $-$ selected", "fixed - best"), ("fixed $-$ RF", "fixed - random forest")))
            + ". Three independent batches of " + ", ".join(str(mcv["stacked - best"][r]["B"]) for r in ("run1", "run2", "run3")) + " resamples, stacked $-$ selected: "
            + "; ".join(f"{f(mcv['stacked - best'][r]['lo'])} to {f(mcv['stacked - best'][r]['hi'])}" for r in ("run1", "run2", "run3"))
            + "; stacked $-$ RF: "
            + "; ".join(f"{f(mcv['stacked - random forest'][r]['lo'])} to {f(mcv['stacked - random forest'][r]['hi'])}" for r in ("run1", "run2", "run3"))
            + ".}\\\\")
for k in ("stacked - best", "stacked - random forest"):
    for r in ("run1", "run2", "run3"):
        assert mcv[k][r]["B"] == {"run1": 150, "run2": 425, "run3": 425}[r], (k, r, mcv[k][r]["B"])
        assert not excl0(mcv[k][r]["lo"], mcv[k][r]["hi"]), (k, r)
TB["t_primary"] = "\n".join(rows)
rows = []
for d in R5["strategies"]:
    lab = d["model"].replace("Best vital-sign model (nested selection)", "Best vital-sign model (selected)")
    if d["d_best_auroc"] is None:
        da_s = dp_s = "--"
    else:
        da, dp = d["d_best_auroc"], d["d_best_ap"]
        da_s, dp_s = f"{sg(da[0])} ({ci(da[1], da[2])})", f"{sg(dp[0])} ({ci(dp[1], dp[2])})"
    rows.append(f"{lab} & {f(d['AUROC'])} ({rng(d['AUROC_ci'])}) & {f(d['AP'])} & {f(d['nAP'])} & {d['slope']:.2f} & {da_s} & {dp_s}\\\\")
TB["t_strategies"] = "\n".join(rows)
def rowd(lab, da, dp, pv="--"): return f"{lab} & {sg(da[0])} ({ci(da[1], da[2])}) & {sg(dp[0])} ({ci(dp[1], dp[2])}) & {pv}\\\\"
def rowr(lab, a, p): return f"{lab} & {sg(a['mean'])} ({ci(a['lo'], a['hi'])}) & {sg(p['mean'])} ({ci(p['lo'], p['hi'])}) & {f(a['p'], 2)}\\\\"
TB["t_signal"] = "\n".join([
    rowd("Stacked $-$ best vitals", R5["primary_fixedpred"]["auroc"], R5["primary_fixedpred"]["ap"]),
    rowd("Without ``transfer''", R5["noref"]["d_best_auroc"], R5["noref"]["d_best_ap"]),
    rowr("No ``transfer'', refit", nrr, rb["stacked(best+text, no 'transfer') - best, AP"]),
    rowd("Linked: stacked $-$ best", R5["transfer_linked"]["d_stack"], R5["transfer_linked"]["d_stack_ap"]),
    rowd("Linked, no ``transfer''", R5["transfer_linked"]["d_stack_noref"], R5["transfer_linked"]["d_stack_noref_ap"]),
    rowd("Text added to ESI $+$ vitals", em["d_auroc"], em["d_ap"]),
    rowd("Demographics, visits (RF)", R5["physiology"]["d_auroc"], R5["physiology"]["d_ap"]),
    rowd("Complete vitals only", cv["d_auroc"], cv["d_ap"]),
    rowd("Control blend", PB['0.7']['text'], R5['perm_blends_ap']['text'], pshort(pr)),
    rowd("\\quad no ``transfer''", PB['0.7']['noref'], R5['perm_blends_ap']['noref'], pshort(pn))])
rows = []
for lab in ("Best vital-sign model", "Stacked fusion", "Fixed blend (ensemble + text)"):
    for k, kl in (("youden", "Youden"), ("sens90", "90\\% sens.")):
        t = R5["thresholds"][lab][k]
        rows.append(f"{lab if k == 'youden' else ''} & {kl} & {f(t['sens'], 2)} & {f(t['spec'], 2)} & {f(t['ppv'], 2)} & {t['alerts_per_1000']:.0f}\\\\")
TB["t_thresholds"] = "\n".join(rows)

# ---------------- clinical language-model baseline (Corrections_1, second round) ----------------
CL = json.load(open(f"{RES}/clm_numbers.json")); CS, CD = CL["single"], CL["diff"]
assert abs(CS["text"]["auroc"][0] - S["p_text"]["AUROC"]) < 1e-9 and abs(CS["stack_best"]["auroc"][0] - S["p_stack_best"]["AUROC"]) < 1e-9
def cs(k, m="auroc"): v = CS[k][m]; return f"{f(v[0])} ({rng(v[1:])})"
def cd(k, m="auroc"): v = CD[k][m]; return f"{sg(v[0])} ({ci(v[1], v[2])})"
for k in ("emb", "emb_noref", "stack_emb", "fixed_emb"): T["clm_" + k] = f(CS[k]["auroc"][0])
T["clm_d_text"] = sg(CD["emb - tfidf (text alone)"]["auroc"][0]); T["clm_d_sb"] = sg(CD["stack_emb - best"]["auroc"][0])
T["clm_d_sr"] = sg(CD["stack_emb - rf"]["auroc"][0])
dt, dsb, dsr, dss, dnr, dfb = (CD[k]["auroc"] for k in ("emb - tfidf (text alone)", "stack_emb - best", "stack_emb - rf",
                                "stack_emb - stack_tfidf", "stack_emb_noref - best", "fixed_emb - best"))
assert dt[0] > 0 and not excl0(dt[1], dt[2]), "text comparison wording"
assert not excl0(dsr[1], dsr[2]) and not excl0(dss[1], dss[2]) and not excl0(dnr[1], dnr[2]), "fusion wording"
assert dsb[1] < 0.0005 and dsb[1] > -0.0005, "stacked-best interval no longer touches zero"
assert dfb[1] > 0, "fixed-blend wording"
assert CS["emb_noref"]["auroc"][0] > CS["text_noref"]["auroc"][0]
T["clm_para"] = (
 "Table~\\ref{tab:clm} compares the TF-IDF text branch with the frozen Bio\\_ClinicalBERT embeddings on the same "
 f"folds. Alone, the embeddings reached an AUROC of {cs('emb')}, against {cs('text')} for TF-IDF (difference "
 f"{cd('emb - tfidf (text alone)')}), and the referral-free embeddings reached {cs('emb_noref')}, against "
 f"{cs('text_noref')}. The clinical representation therefore carried more referral-free information than TF-IDF, "
 "although the difference was within the uncertainty. In fusion the picture changed little. Stacked fusion with the "
 f"embeddings reached {cs('stack_emb')}: {cd('stack_emb - best')} over the selected vital-sign model, an interval "
 f"touching zero, {cd('stack_emb - rf')} over the random forest, and {cd('stack_emb - stack_tfidf')} over stacked "
 f"fusion with TF-IDF. Without ``transfer'' the stacked gain over the selected model was {cd('stack_emb_noref - best')}. "
 f"The fixed blend with the embeddings gained {cd('fixed_emb - best')} over the selected model; the TF-IDF fixed blend "
 "also showed a fixed-prediction gain, which did not survive whole-pipeline refitting (Table~\\ref{tab:primary}). "
 "All intervals here are fixed-prediction intervals and are too narrow.")
T["disc_clm"] = (
 "A pretrained clinical representation of the complaint did somewhat better than TF-IDF on its own "
 f"(AUROC {T['clm_emb']} against {T['text_auc']}) and kept more signal once ``transfer'' was removed "
 f"({T['clm_emb_noref']} against {T['noref_text']}), which suggests that richer text models capture clinical content "
 "that a bag of words misses in short, abbreviated complaints. Its gain in fusion over the random forest "
 f"({T['clm_d_sr']}) was, however, no clearer than with TF-IDF. The question of incremental value therefore does not "
 "turn on the choice of text representation in these data; it needs the larger cohort.")
rows = []
for lab, k in (("TF-IDF, alone", "text"), ("Bio\\_ClinicalBERT, alone", "emb"), ("TF-IDF, no ``transfer''", "text_noref"),
               ("Bio\\_ClinicalBERT, no ``transfer''", "emb_noref"), ("Stacked fusion, TF-IDF", "stack_best"),
               ("Stacked fusion, Bio\\_ClinicalBERT", "stack_emb"), ("Stacked, Bio\\_ClinicalBERT, no ``transfer''", "stack_emb_noref"),
               ("Fixed blend, TF-IDF", "fixed_raw"), ("Fixed blend, Bio\\_ClinicalBERT", "fixed_emb")):
    rows.append(f"{lab} & {cs(k)} & {cs(k, 'ap')}\\\\")
rows.append(r"\midrule")
for lab, k in (("Bio\\_ClinicalBERT $-$ TF-IDF, alone", "emb - tfidf (text alone)"),
               ("Same, no ``transfer''", "emb_noref - tfidf_noref"),
               ("Stacked (BERT) $-$ selected vital-sign", "stack_emb - best"),
               ("Stacked (BERT) $-$ random forest", "stack_emb - rf"),
               ("Stacked (BERT) $-$ stacked (TF-IDF)", "stack_emb - stack_tfidf"),
               ("Stacked (BERT, no ``transfer'') $-$ selected", "stack_emb_noref - best"),
               ("Fixed (BERT) $-$ selected vital-sign", "fixed_emb - best")):
    rows.append(f"{lab} & {cd(k)} & {cd(k, 'ap')}\\\\")
rows += [r"\midrule", r"\multicolumn{3}{@{}p{1.15\columnwidth}@{}}{\footnotesize Same outer folds as the main analysis; the refitted TF-IDF, selected vital-sign and stacked predictions reproduce the saved ones to $10^{-15}$. Embeddings: frozen Bio\_ClinicalBERT, mean of last hidden layer; L2 logistic regression with penalty tuned on inner folds. Fixed blend: 0.7 $\times$ vitals ensemble $+$ 0.3 $\times$ text. Upper rows: AUROC and AP with 95\% CIs; lower rows: differences. All intervals: fixed-prediction, 2,000 patient-cluster resamples; descriptive.}\\"]
TB["t_clm"] = "\n".join(rows)

# ---------------- refit tokens for the Corrections_1 second-round reply ----------------
def _c2(k):
    d = R5["refit"][k]; return f"{sg(d['mean'])} ({f(d['lo'])} to {f(d['hi'])}; $p$ = {d['p']:.2f})"
T["c2_sb"] = _c2("primary: stacked(best+text) - best, AUROC")
T["c2_sr"] = _c2("stacked(best+text) - random forest, AUROC")
T["c2_fb"] = _c2("fixed - best, AUROC")

# ---------------- feature-group ablation (Corrections-1) ----------------
AB = json.load(open(f"{RES}/ablation_numbers.json")); AC = AB["configs"]
def dd(c, k="d_auroc_vs_all"): v = AC[c][k]; return f"{sg(v[0])} ({ci(v[1], v[2])})"
assert abs(AC["all_but_referral"]["auroc"] - S["p_rf"]["AUROC"]) < 1e-9, "ablation base is not the plain random forest"
T["abl_all"], T["abl_clin"] = f(AC["all"]["auroc"]), f(AC["clinical"]["auroc"])
T["abl_cr"], T["abl_ch"] = sg(AC["clinical_referral"]["d_auroc_vs_clinical"][0]), sg(AC["clinical_history"]["d_auroc_vs_clinical"][0])
T["abl_dv"] = sg(AC["drop_vitals"]["d_auroc_vs_all"][0])
avs = AB["all_vs_stacked"]["auroc"]
assert not excl0(avs[1], avs[2]), "full RF vs stacked fusion now differs clearly: revise 'as high as'"
assert AC["all"]["auroc"] >= S["p_stack_best"]["AUROC"]
T["abl_vs_stack_phrase"] = "similar to"
dv = AC["drop_vitals"]["d_auroc_vs_all"]; assert not excl0(dv[1], dv[2]) and abs(dv[0]) < 0.02, "vitals removal wording"
for c in ("clinical_referral", "clinical_admin"):
    assert AC[c]["d_auroc_vs_clinical"][1] > 0, c + " interval no longer above zero"
ch = AC["clinical_history"]["d_auroc_vs_clinical"]; assert ch[0] > 0 and not excl0(ch[1], ch[2]), "history build-up wording"
assert AC["clinical_demo"]["d_auroc_vs_clinical"][0] < 0
for c in ("drop_pain", "drop_demo", "drop_arrival"): assert abs(AC[c]["d_auroc_vs_all"][0]) < 0.01, c
dr = AC["drop_referral"]["d_auroc_vs_all"]; assert dr[0] < 0 and dr[1] < 0 and dr[2] >= -0.0005, "referral LOO wording"
assert abs(AC["clinical"]["auroc"] - S["p_text"]["AUROC"]) < 0.01, "'similar to the text alone' wording"
def cc(c): return f"{f(AC[c]['auroc'])} ({rng(AC[c]['auroc_ci'])})"
T["abl_para"] = (
 f"Table~\\ref{{tab:ablation}} gives the feature-group ablation (Section~III-\\ref{{sec:ablation}}). "
 f"The clinical group alone, the six physiological vital signs and the pain score, reached an AUROC of {cc('clinical')}, "
 f"close to the text model alone ({T['text_auc']}). Adding one group at a time, the text-derived referral indicator added "
 f"{dd('clinical_referral','d_auroc_vs_clinical')}, the administrative and documentation inputs (ambulance arrival and "
 f"missing-value indicators) {dd('clinical_admin','d_auroc_vs_clinical')}, and prior ED visits "
 f"{dd('clinical_history','d_auroc_vs_clinical')}, whereas age and sex changed AUROC by "
 f"{dd('clinical_demo','d_auroc_vs_clinical')}. The full model, which is the plain random forest plus the text-derived referral indicator, "
 f"reached {cc('all')}. Removing one group at a time from it, prior ED visits changed AUROC by {dd('drop_history')}, "
 f"the referral indicator by {dd('drop_referral')}, the missing-value indicators by {dd('drop_missing')}, and the six "
 f"physiological vital signs by only {dd('drop_vitals')}; removing the pain score, age and sex, or arrival mode each "
 f"changed it by less than 0.01. Once the workflow inputs were present, the vital signs added little that these data "
 f"could measure. The random forest with the referral indicator reached an AUROC similar to stacked fusion with the full "
 f"complaint text ({T['abl_all']} against {T['stack_auc']}; difference {sg(avs[0])}, {ci(avs[1], avs[2])}). Because the "
 f"indicator is itself taken from the complaint, this shows that one engineered binary feature from the text captured "
 f"about as much as the full text model added in fusion, not that structured data outperform text. These are "
 f"fixed-prediction intervals, not adjusted for multiplicity, and are descriptive.")
T["disc_abl"] = (
 "The feature-group ablation extends the referral finding from the text to the structured inputs. Physiology alone "
 f"reached an AUROC of only {T['abl_clin']}, about the same as the text alone. Inputs that describe the care process, "
 "namely referral, prior attendance, arrival mode and which measurements were taken, raised it, and once they were "
 f"present, removing the six vital signs changed AUROC by only {T['abl_dv']}. A random forest with the text-derived "
 f"referral indicator did about as well as fusion with the full complaint text ({T['abl_all']} against {T['stack_auc']}). "
 "In these data, then, a substantial part of what both branches contribute appears to be workflow information. This does not mean that "
 "physiology is unimportant in critical illness. It means that, in a small cohort with many referred and frequently "
 "attending patients, workflow signals are easier for a model to learn than physiological ones, and an evaluation "
 "that does not separate them can overstate the clinical value of the text.")
rows = [f"Full model (all groups) & {cc('all')} & -- & --\\\\",
        r"\multicolumn{4}{@{}l}{\textit{Leave one group out (minus full model)}}\\"]
for c, lab in (("drop_vitals", "Physiological vital signs"), ("drop_pain", "Pain score"), ("drop_demo", "Age and sex"),
               ("drop_arrival", "Ambulance arrival"), ("drop_missing", "Missing-value indicators"),
               ("drop_history", "Prior ED visits"), ("drop_referral", "Referral indicator (text-derived)")):
    rows.append(f"\\quad $-$ {lab} & {cc(c)} & {dd(c)} & {dd(c, 'd_ap_vs_all')}\\\\")
rows += [r"\midrule", f"Clinical only (vitals, pain) & {cc('clinical')} & -- & --\\\\",
         r"\multicolumn{4}{@{}l}{\textit{Add one group (minus clinical only)}}\\"]
for c, lab in (("clinical_demo", "Age and sex"), ("clinical_admin", "Arrival, missing-value ind."),
               ("clinical_history", "Prior ED visits"), ("clinical_referral", "Referral indicator (text-derived)")):
    rows.append(f"\\quad $+$ {lab} & {cc(c)} & {dd(c, 'd_auroc_vs_clinical')} & {dd(c, 'd_ap_vs_clinical')}\\\\")
rows += [r"\midrule", r"\multicolumn{4}{@{}p{1.25\columnwidth}@{}}{\footnotesize Random forest retuned in the inner folds on the same outer folds as the main analysis. Full model: the plain random forest's inputs plus the text-derived referral indicator (1 if the complaint contains ``transfer'', an engineered binary feature from the text, not an independent structured field); without it, the model is the plain random forest (AUROC "
         + f(S["p_rf"]["AUROC"]) + r"). Groups: clinical (six vital signs, pain), demographic (age, sex), administrative (ambulance arrival), documentation (seven missing-value indicators), patient history (ED visits in previous 365 days), referral (text-derived). Intervals: 2,000 patient-cluster bootstrap resamples; descriptive.}\\"]
TB["t_ablation"] = "\n".join(rows)

# old tables -> supplement (same builders as v4.10)
import importlib.util, os
spec = importlib.util.spec_from_file_location("ft", os.path.join(os.path.dirname(os.path.abspath(__file__)), "fill_tables_v410.py"))
src = open(spec.origin).read()
src = src.split("for path in sys.argv[2:]:")[0].replace('N = json.load(open(sys.argv[1] + "/all_numbers.json"))', "")
ns = {"N": N, "json": json, "re": re, "sys": sys}; exec(src, ns)
OLD = ns["T"]

def fill(text, tables):
    for name, body in tables.items():
        pat = re.compile(r"(%%%%BEGIN-TABLE %s\n).*?(\n?%%%%END-TABLE %s)" % (name, name), re.S)
        if pat.search(text): text = pat.sub(lambda m: m.group(1) + body + "\n%%END-TABLE " + name, text)
    return text
s = open(TPL).read()
for k, v in T.items(): s = s.replace(f"[[{k}]]", v)
left = re.findall(r"\[\[[a-z_0-9]+\]\]", s); assert not left, left
s = fill(s, TB); s = re.sub(r"\n%%END-TABLE (\w+)\n%%END-TABLE \1", r"\n%%END-TABLE \1", s)
open(OUT, "w").write(s)
json.dump(T, open(OUT + ".tokens.json", "w"), indent=0)
ss = open(STPL).read()
e8 = N["esi"]
S8 = "\n".join([
    f"207 with ESI (AUROC) & {f(e8['auroc'])} & {f(e8['fused'])} & {sg(e8['d_auroc'][0])} ({ci(e8['d_auroc'][1], e8['d_auroc'][2])})\\\\",
    f"207 with ESI (AP) & {f(e8['ap'])} & {f(e8['fused_ap'])} & {sg(e8['d_ap'][0])} ({ci(e8['d_ap'][1], e8['d_ap'][2])})\\\\",
    f"All 222, missing = most urgent & {f(e8['most_urgent']['auroc'])} & {f(e8['most_urgent']['fused'])} & {sg(e8['most_urgent']['d'][0])} ({ci(e8['most_urgent']['d'][1], e8['most_urgent']['d'][2])})\\\\",
    f"All 222, missing = least urgent & {f(e8['least_urgent']['auroc'])} & {f(e8['most_urgent']['fused'])} & {sg(e8['least_urgent']['d'][0])} ({ci(e8['least_urgent']['d'][1], e8['least_urgent']['d'][2])})\\\\",
    f"\\multicolumn{{4}}{{@{{}}l}}{{At ESI 1 or 2: sensitivity {f(e8['sens_le2'])}, specificity {f(e8['spec_le2'])}; trapezoidal AUPRC of ESI {f(e8['trap'])}.}}\\\\"])
S1 = "\n".join(f"{d['weights']} & {d['metric']} & {f(d['fusion'])} ({rng(d['ci'])}) & {sg(d['minus_best'][0])} ({ci(*d['minus_best'][1:])}) & "
                f"{sg(d['minus_rf'][0])} ({ci(*d['minus_rf'][1:])})\\\\" for d in R5["tableS1"])
S9 = "\n".join(f"{d['analysis']} & {d['events']}/{d['visits']} & {f(d['AUROC']['best'])} & {f(d['AUROC']['rf'])} & {f(d['AUROC']['stack'])} & "
                f"{sg(d['AUROC']['d_best'][0])} ({ci(*d['AUROC']['d_best'][1:])}) & {sg(d['AUROC']['d_rf'][0])} ({ci(*d['AUROC']['d_rf'][1:])})\\\\"
                for d in R5["tableS9"])
for d in R5["tableS9"]:
    assert not excl0(*d["AUROC"]["d_best"][1:]) and not excl0(*d["AUROC"]["d_rf"][1:]), d["analysis"]
cvr = [d for d in R5["tableS9"] if d["analysis"] == "Complete vital signs"][0]
assert (cvr["visits"], cvr["events"]) == (193, 53), "complete-vitals counts changed: fix the Methods sentence"
ss = fill(ss, {"S11": S11, "S10": S10, "S9": S9, "S8": S8, "S3": OLD["table3"], "S4": OLD["table4"], "S5": OLD["table5"], "S6": OLD["table6"].replace("Age, sex, arrival etc.", "Age, sex, arrival, prior visits (ensemble)"),
               "S7": OLD["table7"], "tableS1": S1})
for k in ("rb_B",):
    ss = ss.replace(f"[[{k}]]", str(T[k]))
left = re.findall(r"\[\[[a-z_0-9]+\]\]", ss); assert not left, left
open(SOUT, "w").write(ss)
if len(sys.argv) > 7:  # optional: response-letter template and output
    rr = open(sys.argv[6]).read()
    for k, v in T.items(): rr = rr.replace(f"[[{k}]]", v)
    left = re.findall(r"\[\[[a-z_0-9]+\]\]", rr); assert not left, left
    open(sys.argv[7], "w").write(rr)
print("filled", len(T), "numbers and", len(TB), "tables; all wording checks passed")
