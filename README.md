# ed-triage-text-fusion (release v4.11)

Code and results for the paper
**"Evaluating the Incremental Predictive Value of Triage Chief-Complaint Text Beyond Vital Signs
for Critical Outcomes in the Emergency Department"**
(A. Ranjan, Sivakumar R., S. Ko), under review.

Every number, table and figure in the paper is produced by the code in `code/`, run on the
open PhysioNet demonstration files:

- MIMIC-IV-ED Demo v2.2 (doi:10.13026/jzz5-vs76)
- MIMIC-IV Clinical Database Demo v2.2 (doi:10.13026/dp1f-ex47)

Both are open under the ODbL v1.0 licence; download them from PhysioNet (no credentialing needed).

## What is new in v4.11 (compared with v4.10)

- Whole-pipeline (refit) bootstrap increased from 150 to 1,000 patient-level resamples
- Feature-group ablation: clinical vs workflow information (`ablation_v411.py`, `eval_ablation_v411.py`)
- Clinical language-model text branch with frozen Bio_ClinicalBERT embeddings
  (`clinical_lm_v411.py`, `eval_clm_v411.py`)
- Referral-free (no "transfer") text analyses and permuted-label controls
- `fill_v411.py` writes every number into the manuscript templates and stops if a sentence's
  wording no longer matches its numbers

## Requirements

Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18, scikit-learn 1.9.1, shap 0.54.1, matplotlib 3.11.
For the language-model branch only: torch 2.16 and transformers 5.27
(model `emilyalsentzer/Bio_ClinicalBERT`, safetensors revision `refs/pr/16`).

## Rerun everything (v4.11, scripts in `code/`)

    ED=<path to mimic-iv-ed-demo-2.2>; HOSP=<path to mimic-iv-clinical-database-demo-2.2>

    python code/triage_pipeline_v411.py --ed $ED --hosp $HOSP --out results411     # nested CV, 10 x 5 folds
    python code/evaluate_v411.py results411 2000 10000                            # all_numbers.json, SHAP

    # whole-pipeline bootstrap, 1,000 resamples in three batches (run in parallel; ~25-55 s per resample per core)
    python code/refit_bootstrap_v411.py $ED $HOSP rb_a.csv 0 150
    python code/refit_bootstrap_v411.py $ED $HOSP rb_b.csv 150 425
    python code/refit_bootstrap_v411.py $ED $HOSP rb_c.csv 575 425

    python code/permutation_refit_v411.py $ED $HOSP results411 200                # permuted-label control
    python code/permutation_refit_v411.py $ED $HOSP results411 200 noref          # same, referral-free text
    python code/evaluate_r5_v411.py results411 rb_a.csv,rb_b.csv,rb_c.csv figures # r5_numbers.json, Figs. 5-6
    python code/make_figures_v411.py results411 figures                           # Figs. 3-4

    python code/ablation_v411.py $ED $HOSP results411 results411/ablation          # Table 6 (15 configurations)
    python code/eval_ablation_v411.py results411 results411/ablation

    python code/clinical_lm_v411.py $ED $HOSP results411 results411/clinical_lm   # Table 7
    python code/eval_clm_v411.py results411/clinical_lm results411

## Contents of results411/

- `oof_predictions.csv`: per-visit out-of-fold predictions of every model and CV repeat
- `all_numbers.json`, `r5_numbers.json`, `ablation_numbers.json`, `clm_numbers.json`: all reported statistics
- `refit_bootstrap/`: the 1,000 whole-pipeline resamples
  (rb_part1-4: seeds 0-149; rb_part5: 150-574; rb_part6: 575-999)
- `ablation/`: per-visit predictions of the 15 ablation models
- `clinical_lm/`: per-visit predictions of the Bio_ClinicalBERT branch
- `permutation_refit*.json/csv`, `shap_*.csv`, `fold_tables.json`, `cohort*.json/csv`

## Full credentialed MIMIC-IV-ED

The same scripts accept the full MIMIC-IV-ED and MIMIC-IV directories. Under the PhysioNet
credentialed data use agreement, run them only on your own computer, do not send the data to
online services, and do not publish row-level outputs from the full data.

## Archive

GitHub: https://github.com/anuragranjan31072004/ed-triage-text-fusion
Zenodo: v4.10 doi:10.5281/zenodo.25204794; v4.11 is a new version of the same Zenodo record.

## Previous release (v4.10)

The v4.10 scripts and results are kept at the top level of this repository
(`triage_pipeline_v410.py`, `evaluate_v410.py`, `make_figures_v410.py`, `fill_tables_v410.py`,
`oof_predictions.csv`, `all_numbers.json` and others) and in the v4.10 Zenodo record.
The v4.11 pipeline reproduces the v4.10 out-of-fold predictions unchanged.

**Limits:** one small public demo dataset (222 visits, 64 patients, 72 critical), single centre,
no external validation; all analyses are exploratory. Not for clinical use.
