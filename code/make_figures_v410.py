"""
make_figures_v410.py  -  Figures 3-6 for Draft 4.10 (IEEE Access revision R3).

Every value is read from results/all_numbers.json, written by evaluate_v410.py.
No number is typed in by hand.

Usage: python make_figures_v410.py <results_folder> <output_folder>
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"
N = json.load(open(os.path.join(RES, "all_numbers.json")))
os.makedirs(OUT, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))

# palette validated (lightness, chroma, CVD, contrast) with the dataviz checker
LR, RF, GB = "#2a9d8f", "#1f4e9c", "#c8692b"
INK, MUTED, GRID = "#222222", "#6b6b6b", "#dddddd"
ONE = "#1f4e9c"           # single-series colour

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 7.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "legend.frameon": False,
})

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

# --------------------------------------------------------------- Fig. 3
models = [d["model"] for d in N["table3"]]
auc = [(d["AUROC"], *d["AUROC_ci"]) for d in N["table3"]]
ap = [(d["AP"], *d["AP_ci"]) for d in N["table3"]]
prev = N["cohort"]["critical"] / N["cohort"]["visits"]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True)
y = np.arange(len(models))[::-1]
for ax, data, title, chance in ((axs[0], auc, "(a) AUROC", 0.5),
                                (axs[1], ap, "(b) Average precision", prev)):
    for yi, (m, (v, lo, hi)) in zip(y, zip(models, data)):
        mk = "s" if m.startswith("Fixed 70/30, raw") else ("D" if m == "Random forest" else "o")
        ax.plot([lo, hi], [yi, yi], color=ONE, lw=1.4, solid_capstyle="round")
        ax.plot(v, yi, mk, color=ONE, ms=5 if mk != "o" else 4,
                mec="white", mew=0.8, zorder=3)
        ax.text(hi + 0.012, yi, f"{v:.3f}", va="center", fontsize=6.5, color=INK)
    ax.axvline(chance, ls="--", color=MUTED, lw=0.7)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel("Estimate with 95% patient-cluster bootstrap CI")
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
axs[0].set_xlim(0.45, 0.88); axs[1].set_xlim(0.30, 0.83)
axs[0].set_yticks(y); axs[0].set_yticklabels(models)
axs[0].tick_params(axis="y", length=0)
save(fig, "fig3_auroc_ap")

# --------------------------------------------------------------- Fig. 4
comp = [d["comparison"] for d in N["table4"][:6]]
dA = [tuple(d["dAUROC"]) for d in N["table4"][:6]]
dP = [tuple(d["dAP"]) for d in N["table4"][:6]]
fig, ax = plt.subplots(figsize=(3.45, 2.5))
yy = np.arange(len(comp))[::-1]
for off, d, c, mk, lab in ((0.16, dA, RF, "o", "AUROC"), (-0.16, dP, GB, "s", "Average precision")):
    for yi, (v, lo, hi) in zip(yy, d):
        ax.plot([lo, hi], [yi + off]*2, color=c, lw=1.4)
        ax.plot(v, yi + off, mk, color=c, ms=4.5, mec="white", mew=0.7, zorder=3)
    ax.plot([], [], mk + "-", color=c, label=lab, ms=4.5)
ax.axvline(0, color=MUTED, lw=0.7)
ax.set_yticks(yy); ax.set_yticklabels(comp); ax.tick_params(axis="y", length=0)
ax.set_xlabel("Fixed fusion (raw) minus comparator")
lo = min(min(x[1] for x in dA), min(x[1] for x in dP)); hi = max(max(x[2] for x in dA), max(x[2] for x in dP))
ax.set_xlim(np.floor((lo - 0.01) * 50) / 50, np.ceil((hi + 0.01) * 50) / 50)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.5)
ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
save(fig, "fig4_paired_differences")

# --------------------------------------------------------------- Fig. 5
imp = N["shap_importance"]
names = sorted(imp["rf"], key=lambda k: imp["rf"][k] + imp["gb"][k])      # bottom-to-top
v = {"LR": [imp["lr"][k] for k in names], "RF": [imp["rf"][k] for k in names],
     "GB": [imp["gb"][k] for k in names]}
wd = {**N["word_shap"]["negative"], **N["word_shap"]["positive"]}
words = sorted(wd, key=wd.get); v["word_shap"] = [wd[k] for k in words]; v["words"] = words
fig = plt.figure(figsize=(3.45, 4.6))
ax = fig.add_axes([0.32, 0.50, 0.64, 0.45])
yy = np.arange(len(names)); h = 0.26
for k, (key, c, lab) in enumerate((("LR", LR, "Logistic regression"),
                                   ("RF", RF, "Random forest"),
                                   ("GB", GB, "Gradient boosting"))):
    ax.barh(yy + (1 - k) * h, v[key], height=h * 0.9, color=c, label=lab)
ax.set_yticks(yy); ax.set_yticklabels(names); ax.tick_params(axis="y", length=0)
ax.set_xlabel("Mean |SHAP| (probability)")
ax.set_title("(a) Vital-sign models: magnitude only", fontsize=8)
ax.legend(loc="lower right", fontsize=6.5)
ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
ax2 = fig.add_axes([0.32, 0.07, 0.64, 0.30])
w = v["word_shap"]
ax2.barh(np.arange(len(words)), w, height=0.7, color=ONE)
ax2.axvline(0, color=MUTED, lw=0.7)
ax2.set_yticks(np.arange(len(words))); ax2.set_yticklabels(words)
ax2.tick_params(axis="y", length=0)
ax2.set_xlabel("Mean SHAP when word present (log-odds)")
ax2.set_title("(b) Text model (TF-IDF + ridge logistic regression)", fontsize=8)
ax2.set_xlim(min(w) - 0.1, max(w) + 0.1)
ax2.grid(axis="x", color=GRID, lw=0.5); ax2.set_axisbelow(True)
save(fig, "fig5_shap")

# --------------------------------------------------------------- Fig. 6
sens, spec = N["table9"]["sens"], N["table9"]["spec"]
prev = np.linspace(0, 0.5, 201)
caught = 1000 * prev * sens
missed = 1000 * prev * (1 - sens)
fa = 1000 * (1 - prev) * (1 - spec)
fig, ax = plt.subplots(figsize=(3.45, 2.3))
ax.plot(prev * 100, caught, color=RF, lw=2)
ax.plot(prev * 100, missed, color=LR, lw=2)
ax.plot(prev * 100, fa, color=GB, lw=2)
ax.text(50.5, caught[-1], "Caught", va="center", fontsize=7, color=INK)
ax.text(50.5, missed[-1] + 10, "Missed", va="center", fontsize=7, color=INK)
ax.text(50.5, fa[-1] - 10, "False alarms", va="center", fontsize=7, color=INK)
top = max(350, 50 * np.ceil((fa[0] + 30) / 50))
cp = 100 * N["table9"]["cohort_prev"]
for p in (3, cp):
    ax.axvline(p, ls=":", color=MUTED, lw=0.8)
ax.text(3.6, top - 15, "3%", fontsize=6.5, color=MUTED)
ax.text(cp + 0.6, top - 15, f"{cp:.1f}%", fontsize=6.5, color=MUTED)
ax.set_xlim(0, 50); ax.set_ylim(0, top)
ax.set_yticks(np.arange(0, top + 1, 100))
ax.set_xlabel("Critical arrivals (%)")
ax.set_ylabel("Visits per 1,000 arrivals")
ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
save(fig, "fig6_workload")
print("figures written to", OUT)
