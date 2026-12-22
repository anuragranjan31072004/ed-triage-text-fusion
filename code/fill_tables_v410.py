"""
fill_tables_v410.py - writes Tables 3-9 (manuscript) and S1 (supplementary) into the
LaTeX sources from results/all_numbers.json, replacing the body between the
%%BEGIN-TABLE <name> / %%END-TABLE <name> markers. No number is typed by hand.
Usage: python fill_tables_v410.py results manuscript/triage_access_v410.tex manuscript/supplementary_v410.tex
"""
import sys, json, re

N = json.load(open(sys.argv[1] + "/all_numbers.json"))
def f(x):
    if abs(x) < 0.0005: return "0.000"
    s = f"{x:.3f}"; return s.replace("-", "$-$") if x < 0 else s
def sg(x):
    if abs(x) < 0.0005: return "0.000"
    return ("$+$" if x > 0 else "$-$") + f"{abs(x):.3f}"
def ci(a, b): return f"{f(a)}, {f(b)}"
def rng(c): return f"{f(c[0])}--{f(c[1])}"

T = {}
T["table3"] = "\n".join(
    f"{d['model']:<24} & {f(d['AUROC'])} ({rng(d['AUROC_ci'])}) & {f(d['AP'])} ({rng(d['AP_ci'])}) & "
    f"{f(d['trap'])} & {f(d['sens'])} & {f(d['spec'])} & {f(d['prec'])} & {f(d['F1'])}\\\\" for d in N["table3"])
rows = []
for i, d in enumerate(N["table4"]):
    if i == 0: rows.append(r"\multicolumn{5}{@{}l}{\textit{Fixed fusion (raw) minus}}\\")
    if i == 6: rows.append(r"\multicolumn{5}{@{}l}{\textit{Adaptive rule minus matching fixed fusion}}\\")
    lab = d["comparison"].replace("(vs. ", r"(vs.\ ").replace("cal. (", r"cal.\ (")
    a, p = d["dAUROC"], d["dAP"]
    rows.append(f"{lab} & {sg(a[0])} & {ci(a[1], a[2])} & {sg(p[0])} & {ci(p[1], p[2])}\\\\")
T["table4"] = "\n".join(rows)
def pv(p): return r"$<$0.001" if p < 0.001 else f"{p:.3f}"
T["table5"] = "\n".join(
    f"{d['rule']} & {f(d['real'])} & {f(d['block']['mean'])} & {pv(d['block']['p'])} & "
    f"{f(d['within']['mean'])} & {pv(d['within']['p'])} & {pv(d['all']['p'])}\\\\" for d in N["table5"])
T["table6"] = "\n".join(
    f"{d['component'].replace('Eng. ', 'Eng.~').replace(chr(34)+'transfer'+chr(34), '``transfer' + chr(39)*2)} & "
    f"{sg(d['dAUROC'][0])} & {ci(*d['dAUROC'][1:])} & {sg(d['dAP'][0])} & {ci(*d['dAP'][1:])}\\\\"
    for d in N["table6"])
rows = []
for m, lab in (("AUROC", "AUROC"), ("AP", "Average precision")):
    rows.append(r"\multicolumn{7}{@{}l}{\textit{%s}}\\" % lab)
    for d in N["table7"]:
        x = d[m]
        rows.append(f"{d['analysis']} & {d['events']}/{d['visits']} & {f(x['ens'])} & {f(x['rf'])} & {f(x['fixed'])} & "
                    f"{sg(x['d_ens'][0])} ({ci(*x['d_ens'][1:])}) & {sg(x['d_rf'][0])} ({ci(*x['d_rf'][1:])})\\\\")
T["table7"] = "\n".join(rows)
T["table8"] = "\n".join(
    f"{d['score']} & {f(d['brier'])} & {f(d['ece'])} & {f(d['intercept'])} & {d['slope']:.2f}\\\\" for d in N["table8"])
a = N["table9"]
T["table9"] = (f"{100*a['cohort_prev']:.1f}\\% (this cohort) & {a['cohort']['caught']:.0f} & {a['cohort']['missed']:.0f} & "
               f"{a['cohort']['false_alarms']:.0f} & {a['cohort']['precision']:.2f}\\\\\n"
               f"3\\% (assumed) & {a['assumed3']['caught']:.0f} & {a['assumed3']['missed']:.0f} & "
               f"{a['assumed3']['false_alarms']:.0f} & {a['assumed3']['precision']:.2f}\\\\")
T["tableS1"] = "\n".join(
    f"{d['weights']} & {d['metric']} & {f(d['fusion'])} ({rng(d['ci'])}) & {sg(d['minus_ens'][0])} "
    f"({ci(*d['minus_ens'][1:])}) & {sg(d['minus_rf'][0])} ({ci(*d['minus_rf'][1:])})\\\\" for d in N["tableS1"])

for path in sys.argv[2:]:
    s = open(path).read()
    for name, body in T.items():
        pat = re.compile(r"(%%%%BEGIN-TABLE %s\n).*?(\n%%%%END-TABLE %s)" % (name, name), re.S)
        if pat.search(s):
            s = pat.sub(lambda m: m.group(1) + body + m.group(2), s)
            print("filled", name, "in", path)
    open(path, "w").write(s)
