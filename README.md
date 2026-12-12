# From Static Heuristics to Dynamic Personalization: A Data-Driven Approach for Predicting Sick Leave Duration in Occupational Accident Insurance
Code for my Master's thesis in **Medical Informatics at the University of Tübingen**.

**Student/Author:** Anđela Grizelj

**Supervisors:** Prof. Dr. Carsten Eickhoff and Dr. Tjeerd Dijkstra

The thesis asks whether the duration of sick leave after a work accident can be forecast better by
a learned model than by the rule-based instrument currently used in the German statutory accident
insurance. This repository contains the complete analysis: data preparation, feature construction,
all trained models, the ablation studies and the scripts that produce the figures and tables of the
thesis.

> **Note on the data.** The models were developed and evaluated on the **UVCD**
> (Unfall-Versicherungs-Controlling-Datenbank) extract, which is **not public**. It is released under
> a data-use agreement and is **not** part of this repository, nor are any files derived from it.
> See [Data availability](#data-availability).

---

## Table of contents

- [The problem](#the-problem)
- [What the project does](#what-the-project-does)
- [What is evaluated](#what-is-evaluated)
- [Headline results](#headline-results)
- [Repository structure](#repository-structure)
- [Data availability](#data-availability)
- [Setup](#setup)
- [Running the pipeline](#running-the-pipeline)
- [Reproducibility](#reproducibility)
- [Licence](#licence)
- [Contact](#contact)

---

## The problem

Every work accident in the German statutory accident insurance is planned with an expected duration
of incapacity for work. That expectation comes from the **Weller** encoding, a lookup table in
operational use since 1999 that maps a diagnosis key plus a severity grade to a number of weeks.

The limitation is structural: the table returns **one value per diagnosis**, with no information
about the individual patient. Two people with the same diagnosis, but different age, secondary
injuries or pre-existing conditions, receive the same forecast.

This thesis tests whether a learned model, using only the documentation available when a case is
opened, produces a better individual forecast, and where any improvement comes from.

## What the project does

The work is organised in five stages:

1. **Data preparation.** Cleaning and filtering of the raw extract, decoding of the coded injury
   attributes against the DGUV key catalogue, exclusion of cases that cannot be scored (no treatment
   description, duplicate case numbers, sentinel codes, zero duration, duration above the
   administrative boundary).
2. **Feature construction.** Three information sources are combined into a single feature matrix:
   - 23 tabular features derived from the record (demography, injury, occupation, pre-existing
     conditions, encoded diagnosis);
   - text embeddings of the free-text treatment descriptions, produced with a German clinical
     language model and reduced by PCA;
   - code embeddings of the diagnosis keys, produced with a variational autoencoder over the
     multi-hot representation.
3. **Modelling.** Several model families are trained on identical splits and features:
   - reference models: lasso, random forest, XGBoost, TabPFN;
   - a multimodal neural network with a shared trunk and six heads;
   - a mechanism-routed mixture of experts (one expert per injury mechanism);
   - independent per-mechanism regressors (no shared trunk);
   - two-stage models with a learned gate (threshold, overlapping, residual).
4. **Evaluation.** All models are compared against the Weller rule on the same held-out period, using
   a temporal split so that every reported number is a forward forecast. Metrics, confidence
   intervals, group-level fairness and the error structure by duration, mechanism and body region
   are computed.
5. **Analysis and reporting.** Ablation studies, seed-stability analysis, worst-case analysis and the
   scripts that generate the figures and tables used in the thesis.

## What is evaluated

| Question | Experiment |
|---|---|
| How accurate is the rule on unseen cases? | The Weller encoding applied unchanged to the test period |
| Does a learned model improve on it, and by how much? | Full model comparison on identical data and splits |
| Which information drives the improvement? | Nested modality ablation (tabular → text → codes → secondary text → secondary codes) |
| Does routing to specialised models help? | Mechanism-routed mixture of experts, independent regressors, learned two-stage gates, oracle routing |
| Does the choice of objective matter? | Loss ablation: MSE, L1, Huber, log-MSE, Gamma |
| Where does the model fail? | Calibration, error by duration bucket, tail coverage, worst cases |
| Is the error distributed fairly? | Group comparison by sex, age band and occupational group with effect sizes |
| Is the result stable? | Three seeds per architecture; performance by calendar quarter |

## Headline results

On the held-out test period (all models trained on data before January 2024):

| Model | MAE (weeks) | RMSE | R² | Bias |
|---|---|---|---|---|
| Weller rule | 3.82 | 5.35 | 0.213 | +0.68 |
| XGBoost (full features) | 3.24 | 4.71 | 0.391 | +0.43 |
| Single neural network | 3.14 | 4.69 | 0.395 | −0.15 |
| Mixture of experts (6 experts) | **3.12** | **4.67** | **0.402** | **+0.005** |

- About **18 % lower mean absolute error** than the rule, and the share of forecasts within two
  weeks of the observed duration rises from 38.6 % to 49.4 %.
- The improvement comes from the **free text**, not from the architecture: the text blocks carry the
  entire gain, while the learned code embeddings add nothing measurable.
- Learned routing **hurts**: a two-stage model with a gate of AUC 0.836 performs worse than not
  routing at all, because a good ranking is not the same as a good decision at a usable threshold.
- The tail of very long absences remains unresolved. The limitation is the information available at
  intake, not the model capacity.

## Repository structure

```
project/
├── 01_dataset_analysis.ipynb          First look at the raw extract: columns, types, missingness
├── 02_dataset_filtering.ipynb         Cleaning, filtering and decoding of the injury attributes
├── 03_plots.ipynb                     Exploratory plots of the cleaned data
├── 04_feature_importance_with_wellerkeys.ipynb   Importance of diagnosis keys before modelling
├── 05_zero_extreme_analysis.ipynb     Analysis of the excluded boundary groups (zero / >270 days)
├── 06_weller_analysis.ipynb           Full characterisation of the rule: accuracy, calibration, errors
├── 07_feature_engineering.ipynb       Construction of the engineered feature table
├── 08_protected_groups.ipynb          Group-level analysis of the rule
├── 09_reference_models.ipynb          Overview of the classical reference models
├── 09a_random_forest.ipynb            Random forest: training, evaluation, importance, plots
├── 09b_xgboost.ipynb                  XGBoost: training, evaluation, importance, plots
├── 10_diagnosis_codes_vae.ipynb       VAE over the diagnosis-code multi-hot; latent-space analysis
├── 11_tabpfn.ipynb                    TabPFN: data preparation and reference run
├── 12_medbert_pca.ipynb               PCA of the clinical text embeddings (train-only fit)
├── 13_ensembles.ipynb                 Blending experiments and post-hoc model comparisons
│
├── old_new_attributes.txt             Mapping from the raw column names to the analysis names
├── uvcd_utils.py                      Shared helpers (key parsing, Weller duration, mappings)
├── reference_models_tiers.py          Reference models on the standard and full feature tiers
├── lasso_regression.py                Lasso reference model with interactions
├── lasso_regression_no_interaction.py Lasso reference model without interactions
├── tabpfn_v3-5.py                     TabPFN-3.5 reference run with saved results
├── 13_nn_vs_xgboost.py                Direct comparison of the neural model with XGBoost
├── analysis_model_comprisons.py       Consolidation of all runs into comparison tables
├── fairness_analysis.py               Group-level fairness with effect sizes and equivalence margin
├── injury_mechanism.py                Mechanism-level analysis
├── secondary_diagnoses_analysis.py    Descriptive analysis of the secondary diagnoses
├── secondary_diagnoses_medbert.py     Text embeddings of the secondary diagnoses
├── secondary_diagnoses_vae.py         Code embeddings of the secondary diagnoses
│
├── multi-modal_neural_net/            Single multimodal network and the mixture of experts
│   ├── multi-modal_neural_network.py
│   ├── multi-modal_neural_network_analysis.py
│   ├── multi-modal_moe_v1.py
│   ├── multi-modal_moe_v2.py
│   └── multi-modal_moe_evaluation.py
│
├── per-mechanism_regressors/          Six independent regressors, no shared trunk
│   ├── six_ind_regressors_v1.py
│   └── six_ind_regressors_v2.py
│
├── two_stage/                         Two-stage models with a learned gate
│   ├── two_stage_nn.py
│   ├── two_stage_overlap.py
│   ├── two_stage_residual_classifier.py
│   ├── two_stage_routing_analysis.py
│   └── two_stage_xgb.py
│
├── ablation_study/                    Controlled experiments
│   ├── modality_experiment.py         Nested feature-block ablation
│   ├── loss_experiment.py             Loss-function ablation
│   ├── posthoc_attributes_experiment.py  Post-outcome feature ablation
│   └── seed_stability_experiment.py   Run-to-run variation
│
├── thesis_figures/                    Figure generation
│   ├── thesis_figures.py              All result figures (English, vector PDF)
│   └── body_map_figures.R             Body-map figures for the error by body region (R + CHOIRBM)
│
├── data/                              NOT IN THE REPOSITORY — see Data availability
├── results/                           NOT IN THE REPOSITORY — model outputs and metrics
├── figures/                           NOT IN THE REPOSITORY — generated figures
├── sheets/                            NOT IN THE REPOSITORY — derived tables
├── weller_method_embeddings.pkl       Local cache, NOT IN THE REPOSITORY (≈230 MB)
│
├── LICENSE                            MIT licence (code only)
├── .gitignore                         Excludes all data and derived artefacts
└── README.md
```

**A note on the numbering.** The notebooks are numbered in the order in which the analyses were
developed, which is close to but not identical to the order of execution. The pipeline order is
given in [Running the pipeline](#running-the-pipeline).

## Data availability

The UVCD extract is **not public** and is **not included** in this repository.

- It is pseudonymised patient and claims data of the German statutory accident insurance, released
  to the University under a data-use agreement.
- The Weller encoding table is a licensed product of the Forschungsgesellschaft für angewandte
  Systemsicherheit und Arbeitsmedizin (FSA) and is likewise not redistributed.
- No individual records, extracts, derived tables, trained model files or figures produced from the
  data are published here.

Consequently, the scripts cannot be run end-to-end without access to the extract. What the
repository documents is every modelling and evaluation decision, so that the analysis can be
inspected and, given equivalent data access, repeated.

A reader with access to the extract can regenerate the analytic sample with the cleaning notebook
and reproduce the reported results with the scripts in the order below.

## Setup

Python 3.10 was used for all results. The main dependencies:

```
python 3.10
numpy
pandas
scipy
scikit-learn       # reference models, PCA, metrics
xgboost            # gradient-boosted reference model
torch              # neural models
tabpfn             # TabPFN reference model
matplotlib
joblib
```

The body-map figures additionally require **R** with the `CHOIRBM` package:

```r
install.packages(c("CHOIRBM", "ggplot2", "dplyr", "tibble", "scales"))
```

A `requirements.txt` can be generated from the working environment with `pip freeze > requirements.txt`.

## Running the pipeline

The stages are sequential and communicate through cached files, so each stage only has to be run
once. Paths in the scripts are relative to the project root.

| Stage | What it does | Scripts / notebooks |
|---|---|---|
| 1 | Clean and decode the raw extract | `02_dataset_filtering.ipynb` |
| 2 | Exploratory analysis, boundary groups, the rule | `01`, `03`, `05`, `06`, `08` |
| 3 | Feature engineering | `07_feature_engineering.ipynb` |
| 4 | Text and code representations | `secondary_diagnoses_medbert.py`, `secondary_diagnoses_vae.py`, `10_diagnosis_codes_vae.ipynb`, `12_medbert_pca.ipynb` |
| 5 | Reference models | `reference_models_tiers.py`, `tabpfn_v3-5.py`, notebooks `09a`, `09b`, `11` |
| 6 | Proposed models | `multi-modal_neural_net/`, `per-mechanism_regressors/`, `two_stage/` |
| 7 | Ablation studies | `ablation_study/` |
| 8 | Consolidation and analysis | `analysis_model_comprisons.py`, `fairness_analysis.py`, `injury_mechanism.py` |
| 9 | Figures | `thesis_figures/thesis_figures.py`, `thesis_figures/body_map_figures.R` |

Each training script writes its predictions, a metrics file and the test metadata into its own
results directory. The comparison tables are generated from those files rather than transcribed, so
a table and the run that produced it stay linked.

## Reproducibility

- **Temporal split.** All models are trained on cases before 19 January 2024 and evaluated on the
  cases that follow. The test period is never used for model selection; early stopping uses an
  internal validation split of the training period.
- **Seeds.** The two main neural designs — the mixture of experts and the six independent
  regressors — were trained with three seeds each to estimate run-to-run variation.
- **Bootstrap.** Confidence intervals come from a paired bootstrap over test cases.
- **Alignment checks.** Where columns are joined from a second table, the join is made on a content
  fingerprint of the shared features rather than on row position, followed by an assertion that the
  joined target equals the target the predictions were made against. This is deliberate: a positional
  join across two sorted tables produced a silently wrong baseline during development, and the check
  exists so that it cannot happen unnoticed again.
- **Artefacts.** Every run keeps the full test predictions, not only the aggregate metrics, so that
  any table can be recomputed and any error inspected case by case.

## Licence

Released under the **MIT licence**. See [LICENSE](LICENSE).

The licence covers the **code only**. It does not extend to the UVCD data, to the Weller encoding
table, or to any artefact derived from them, none of which are distributed here.

## Contact

**Andela Grizelj**
Master's thesis, Medical Informatics, University of Tübingen
Supervisors: Prof. Dr. Carsten Eickhoff, Dr. Tjeerd Dijkstra

For questions about the data, please contact the data holders directly.
