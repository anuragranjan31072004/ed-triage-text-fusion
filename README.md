# ed-triage-text-fusion

Code and per-visit results for: A. Ranjan, Sivakumar R., S. Ko, "Adding the Typed Chief
Complaint to Vital Signs at Emergency Triage: An Exploratory, Patient-Separated Evaluation
of Fixed and Confidence-Weighted Fusion", IEEE Access (under review), release v4.10.

## Question and answer

Does adding the typed chief complaint to vital signs help to predict critical outcomes at triage? In this small exploratory study, perhaps slightly.

| Model | AUROC (95% interval) | Average precision (95% interval) |
|---|---|---|
| Vital signs only (ensemble) | 0.702 (0.622–0.770) | 0.533 (0.426–0.683) |
| Text only | 0.646 (0.571–0.720) | 0.494 (0.386–0.647) |
| Fixed 70/30 fusion | 0.721 (0.647–0.783) | 0.577 (0.468–0.710) |

Compared with vital signs alone, fixed fusion changed AUROC by +0.020 (95% interval -0.003 to +0.045) and average precision by +0.045 (95% interval +0.016 to +0.063). The cohort has 222 visits from 64 patients, with 72 critical outcomes. All values come from `all_numbers.json`.

**Limits:** one small public demo dataset, no external validation. Not for clinical use.

## Data (not included)
Download, free and without credentialing, from PhysioNet and unzip next to the code:
- MIMIC-IV-ED Demo v2.2, doi:10.13026/jzz5-vs76
- MIMIC-IV Clinical Database Demo v2.2, doi:10.13026/dp1f-ex47
  (only hosp/admissions, hosp/patients and icu/icustays are used)

## Reproduce every table and figure
    pip install -r requirements.txt
    python triage_pipeline_v410.py --ed mimic-iv-ed-demo-2.2 --hosp mimic-iv-clinical-database-demo-2.2 --out .   # ~11 min
    python evaluate_v410.py . 2000 10000          # ~3 min, writes all_numbers.json
    python make_figures_v410.py . figures
    python fill_tables_v410.py . <manuscript.tex> <supplementary.tex>

## Files
- triage_pipeline_v410.py: cohort, models, nested cross-validation, SHAP
- evaluate_v410.py: every table and in-text number (bootstrap, shuffle control)
- make_figures_v410.py, fill_tables_v410.py: figures and LaTeX tables
- oof_predictions.csv: per visit x repeat, every model's score and cut-off
- shap_tab.csv, shap_words.csv, fold_tables.json, cohort.json, cohort_visits.csv
- all_numbers.json: every number reported in the paper

## Licences
Code: MIT (LICENSE). The CSV and JSON results files are derived from the MIMIC-IV-ED Demo
and MIMIC-IV Clinical Database Demo, which are available under the Open Data Commons
Open Database License v1.0 (https://opendatacommons.org/licenses/odbl/1-0/); these derived
files are shared under the same licence.
