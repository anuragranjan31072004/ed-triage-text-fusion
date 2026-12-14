 # ed-triage-text-fusion

Code and per-visit results for: A. Ranjan, Sivakumar R., S. Ko, "Adding the Typed Chief
Complaint to Vital Signs at Emergency Triage: An Exploratory, Patient-Separated Evaluation
of Fixed and Confidence-Weighted Fusion", IEEE Access (under review), release v4.10.

## Data (not included)
Download, free and without credentialing, from PhysioNet and unzip next to the code:
- MIMIC-IV-ED Demo v2.2, doi:10.13026/jzz5-vs76
- MIMIC-IV Clinical Database Demo v2.2, doi:10.13026/dp1f-ex47
  (only hosp/admissions, hosp/patients and icu/icustays are used)

## Reproduce every table and figure
    pip install numpy pandas scipy scikit-learn==1.9.1 shap==0.54.1 matplotlib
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
