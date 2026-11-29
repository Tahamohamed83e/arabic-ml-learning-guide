# Implementation Plan / خطة التنفيذ

## Phase 1 — Foundation / الأساسيات
- Root `README.md`, `requirements.txt`, `.gitignore`.
- `00_ML_Algorithms_Guide/` comparison, decision, metrics, preprocessing guides.
- Shared package `ml_playground/` for dataset loading, EDA, preprocessing, pipelines, evaluation, plotting, notebook generation.
- Dataset registry with explicit, verified sources. Kaggle API is not installed/configured in this environment; openly accessible OpenML/UCI/scikit-learn datasets will be used and documented honestly.

## Phase 2 — Data acquisition / جلب البيانات
- Download one distinct real dataset per algorithm into `data/raw/`.
- Save a manifest with source URLs, row counts, target definitions, and retrieval status.
- Never generate synthetic data as a substitute for a real dataset.

## Phase 3 — Projects / المشاريع
- 18 algorithm projects (5 regression, 7 classification, 3 clustering, 3 dimensionality reduction).
- Each project: bilingual README, `data/{raw,processed}`, four notebooks, five meaningful `src/` modules, `models/`, `reports/figures/`, `requirements.txt`.
- Every supervised project uses `ColumnTransformer` inside `Pipeline`; split before fitting preprocessing.

## Phase 4 — Comparison / المقارنة
- Regression, classification, clustering comparison notebooks using identical splits and consistent preprocessing.

## Phase 5 — Verification / التحقق
- Validate notebook JSON, import modules, run training/evaluation scripts and every notebook.
- Check metrics, artifacts, leakage safeguards, and document anything not executed.
- Exact per-project results are generated in `PROJECT_STATUS.md`; dataset provenance is in `DATASET_REGISTRY.md`.
