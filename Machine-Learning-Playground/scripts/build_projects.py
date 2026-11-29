"""Generate all algorithm-project scaffolding, notebooks and bilingual READMEs.

Run again after training to refresh README evaluation sections with real metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from knowledge_base import KNOWLEDGE

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ml_playground import data, eda, notebook_factory, registry  # noqa: E402

CATEGORY_FOLDER = {
    "regression": "01_Regression",
    "classification": "02_Classification",
    "clustering": "03_Clustering",
    "dimensionality_reduction": "04_Dimensionality_Reduction",
}

EDUCATION_LABELS = [
    ("what", "What is it?", "ما هي؟"),
    ("problem", "What problem does it solve?", "ما المشكلة التي تحلها؟"),
    ("intuition", "Intuition / كيف تعمل حدسياً"),
    ("math", "Mathematical foundation / الأساس الرياضي"),
    ("equations", "Important equations / معادلات مهمة"),
    ("hyperparameters", "Important hyperparameters / معلمات مهمة"),
    ("effects", "How each hyperparameter affects the model / أثر كل معلمة"),
    ("when_use", "When to use it / متى تستخدمها"),
    ("when_avoid", "When to avoid it / متى تتجنبها"),
    ("assumptions", "Assumptions / الافتراضات"),
    ("advantages", "Advantages / المزايا"),
    ("disadvantages", "Disadvantages / العيوب"),
    ("complexity", "Computational complexity / التعقيد الحسابي"),
    ("mistakes", "Common mistakes / أخطاء شائعة"),
    ("applications", "Real-world applications / تطبيقات واقعية"),
]

DATA_LOADER_SRC = '''"""Dataset loader for __PROJECT_ID__."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ml_playground import data, registry


def load_data() -> "pd.DataFrame":
    """Return the raw DataFrame from ``data/raw/dataset.csv``."""
    return data.load_raw_dataset(PROJECT_ROOT)


def main() -> None:
    """Print dataset information; optionally re-download the real source."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Re-fetch from the documented source")
    args = parser.parse_args()
    if args.download:
        spec = registry.get_spec("__PROJECT_ID__")
        frame, info = data.download_dataset(spec.project_id)
        data.save_raw_dataset(frame, info, PROJECT_ROOT)
    frame = load_data()
    info_path = PROJECT_ROOT / "data" / "raw" / "dataset_info.json"
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        print("Source:", info["source_url"])
        print("Target:", info["target_description"])
    print("Shape:", frame.shape)
    print("Columns:", list(frame.columns))
    print("Missing values:", int(frame.isna().sum().sum()))
    print("Target summary:")
    print(frame["target"].describe(include="all").to_string())


if __name__ == "__main__":
    main()
'''

PREPROCESSING_SRC = '''"""Leakage-safe preprocessing for __PROJECT_ID__."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ml_playground import data, preprocessing


def build_splits():
    """Engineer deterministic features and save train/test CSVs."""
    frame = data.load_raw_dataset(PROJECT_ROOT)
    config = data.load_project_config(PROJECT_ROOT)
    split = preprocessing.prepare_split(frame, config["project_id"], config["category"])
    preprocessing.save_split(split, PROJECT_ROOT)
    return split


def main() -> None:
    split = build_splits()
    print("Train shape:", split["X_train"].shape)
    print("Test shape:", split["X_test"].shape)
    print("Stratified:", split["stratified"])
    print("Numeric:", split["numeric_features"])
    print("Categorical:", split["categorical_features"])
    print("Saved:", PROJECT_ROOT / "data" / "processed")


if __name__ == "__main__":
    main()
'''

TRAIN_SRC = '''"""Train and tune the __ALGORITHM__ pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ml_playground import data, evaluation, models, preprocessing, training, visualization

PROJECT_ID = "__PROJECT_ID__"


def supervised_run(config: dict) -> dict:
    """Grid-search a supervised Pipeline and evaluate once on the test set."""
    X_train, X_test, y_train, y_test = preprocessing.load_split_files(PROJECT_ROOT)
    pipeline = models.build_supervised_pipeline(PROJECT_ID, X_train)
    search = training.tune_supervised(
        pipeline, models.get_param_grid(PROJECT_ID), X_train, y_train, config["category"]
    )
    best = search.best_estimator_
    predictions = best.predict(X_test)
    if config["category"] == "regression":
        metrics = evaluation.regression_metrics(y_test, predictions, X_train.shape[1])
        visualization.plot_regression_diagnostics(y_test, predictions, PROJECT_ROOT / "reports" / "figures")
    else:
        probabilities = best.predict_proba(X_test) if hasattr(best, "predict_proba") else None
        metrics = evaluation.classification_metrics(y_test, predictions, probabilities)
        visualization.plot_confusion_matrix(
            metrics["confusion_matrix"], metrics["classes"],
            PROJECT_ROOT / "reports" / "figures" / "confusion_matrix.png",
            "Test Confusion Matrix",
        )
        if probabilities is not None:
            visualization.plot_probability_curves(
                y_test, probabilities, metrics["classes"], PROJECT_ROOT / "reports" / "figures"
            )
    summary = {"best_params": search.best_params_, "best_cv_score": search.best_score_}
    return best, metrics, summary


def unsupervised_run(config: dict) -> tuple:
    """Tune by internal metrics and evaluate without using labels for fitting."""
    frame = data.load_raw_dataset(PROJECT_ROOT)
    features = frame.drop(columns=["target"])
    labels = frame["target"]
    pipeline = models.build_unsupervised_pipeline(PROJECT_ID, features)
    best, params, results = training.tune_unsupervised_manual(
        pipeline, features, labels, config["category"], models.get_param_grid(PROJECT_ID)
    )
    _, transformed, output = training.output_from_fitted(best, features, config["category"])
    if config["category"] == "clustering":
        metrics = evaluation.clustering_metrics(transformed, output)
        visualization.plot_clustering_results(
            transformed, output, metrics, PROJECT_ROOT / "reports" / "figures"
        )
    else:
        metrics = evaluation.dimred_metrics(
            transformed, output, labels, model=best.named_steps["model"]
        )
        visualization.plot_dimred_results(
            output, labels, PROJECT_ROOT / "reports" / "figures", "2D embedding by label"
        )
        if "Explained_Variance_Ratio" in metrics:
            visualization.plot_explained_variance(
                metrics["Explained_Variance_Ratio"],
                PROJECT_ROOT / "reports" / "figures" / "explained_variance.png",
            )
    visualization.plot_tuning_results(
        results, PROJECT_ROOT / "reports" / "figures" / "parameter_tuning.png",
        "Unsupervised Parameter Selection",
    )
    summary = {"best_params": params, "best_selection_score": results[0]["selection_score"]}
    return best, metrics, summary


def main() -> None:
    config = data.load_project_config(PROJECT_ROOT)
    if config["category"] in {"regression", "classification"}:
        best, metrics, summary = supervised_run(config)
    else:
        best, metrics, summary = unsupervised_run(config)
    training.save_model(best, PROJECT_ROOT)
    evaluation.save_metrics(PROJECT_ROOT, "final_test", metrics)
    preprocessing.save_json(summary, PROJECT_ROOT / "reports" / "training_summary.json")
    print(json.dumps({"summary": summary, "metrics": metrics}, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
'''.replace("-> tuple:", "-> tuple:")

EVALUATE_SRC = '''"""Reload the trained pipeline and recompute evaluation metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ml_playground import data, evaluation, preprocessing, training

PROJECT_ID = "__PROJECT_ID__"


def main() -> None:
    config = data.load_project_config(PROJECT_ROOT)
    model = training.load_model(PROJECT_ROOT)
    if config["category"] in {"regression", "classification"}:
        X_train, X_test, y_train, y_test = preprocessing.load_split_files(PROJECT_ROOT)
        predictions = model.predict(X_test)
        if config["category"] == "regression":
            metrics = evaluation.regression_metrics(y_test, predictions, X_train.shape[1])
        else:
            probabilities = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
            metrics = evaluation.classification_metrics(y_test, predictions, probabilities)
    else:
        frame = data.load_raw_dataset(PROJECT_ROOT)
        features = frame.drop(columns=["target"])
        _, transformed, output = training.output_from_fitted(model, features, config["category"])
        if config["category"] == "clustering":
            metrics = evaluation.clustering_metrics(transformed, output)
        else:
            metrics = evaluation.dimred_metrics(
                transformed, output, frame["target"], model=model.named_steps["model"]
            )
    evaluation.save_json(metrics, PROJECT_ROOT / "reports" / "evaluation.json")
    print(json.dumps(metrics, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
'''

VISUALIZATION_SRC = '''"""Generate the project's EDA and model-diagnostic figures."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ml_playground import data, eda, evaluation, registry, training, visualization


def main() -> None:
    figures = PROJECT_ROOT / "reports" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    config = data.load_project_config(PROJECT_ROOT)
    spec = registry.get_spec(config["project_id"])
    frame = data.load_raw_dataset(PROJECT_ROOT)
    eda.plot_eda(frame, figures, spec.category)
    model_path = PROJECT_ROOT / "models" / "model.joblib"
    if not model_path.is_file():
        print("EDA figures written. Train a model to add diagnostics.")
        return
    model = training.load_model(PROJECT_ROOT)
    if config["category"] in {"clustering", "dimensionality_reduction"}:
        features = frame.drop(columns=["target"])
        _, transformed, output = training.output_from_fitted(model, features, config["category"])
        if config["category"] == "clustering":
            metrics = evaluation.clustering_metrics(transformed, output)
            visualization.plot_clustering_results(transformed, output, metrics, figures)
        else:
            visualization.plot_dimred_results(
                output, frame["target"], figures, "2D embedding coloured by label"
            )
    else:
        from ml_playground import preprocessing
        _, X_test, _, y_test = preprocessing.load_split_files(PROJECT_ROOT)
        predictions = model.predict(X_test)
        if config["category"] == "regression":
            visualization.plot_regression_diagnostics(y_test, predictions, figures)
        else:
            metrics = evaluation.classification_metrics(y_test, predictions)
            visualization.plot_confusion_matrix(
                metrics["confusion_matrix"], metrics["classes"],
                figures / "confusion_matrix.png", "Test Confusion Matrix",
            )
    print("Figures written to", figures)


if __name__ == "__main__":
    main()
'''


def project_directory(spec: registry.DatasetSpec) -> Path:
    """Return the project directory for a registry entry."""
    return REPO_ROOT / CATEGORY_FOLDER[spec.category] / spec.project_id


def write_project_json(spec: registry.DatasetSpec, project_dir: Path) -> None:
    """Write the marker/config file used by notebooks and scripts."""
    payload = {
        "project_id": spec.project_id,
        "algorithm": spec.algorithm,
        "category": spec.category,
        "dataset_name": spec.display_name,
        "source_url": spec.public_url,
        "random_state": 42,
    }
    (project_dir / "project.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def write_sources(spec: registry.DatasetSpec, project_dir: Path) -> None:
    """Create the five meaningful src modules."""
    src_dir = project_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    substitutions = {
        "__PROJECT_ID__": spec.project_id,
        "__ALGORITHM__": spec.algorithm,
    }
    files = {
        "data_loader.py": DATA_LOADER_SRC,
        "preprocessing.py": PREPROCESSING_SRC,
        "train.py": TRAIN_SRC,
        "evaluate.py": EVALUATE_SRC,
        "visualization.py": VISUALIZATION_SRC,
    }
    for name, template in files.items():
        content = template
        for key, value in substitutions.items():
            content = content.replace(key, value)
        (src_dir / name).write_text(content, encoding="utf-8")


def write_notebooks(spec: registry.DatasetSpec, project_dir: Path) -> None:
    """Create four validated, project-specific notebooks."""
    notebook_dir = project_dir / "notebooks"
    knowledge = KNOWLEDGE[spec.project_id]
    cells_map = {
        "01_Data_Understanding_and_EDA.ipynb": notebook_factory.notebook_01(spec, knowledge),
        "02_Data_Preprocessing_and_Feature_Engineering.ipynb": notebook_factory.notebook_02(spec, knowledge),
        "03_Model_Training_and_Evaluation.ipynb": notebook_factory.notebook_03(spec, spec.category, knowledge),
        "04_Model_Interpretation.ipynb": notebook_factory.notebook_04(spec, spec.category, knowledge),
    }
    for name, cells in cells_map.items():
        notebook_factory.write_notebook(notebook_dir / name, cells)


def _format_value(value: object) -> str:
    """Format metric values for Markdown."""
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)[:300]
    return str(value)


def _metrics_section(spec: registry.DatasetSpec, project_dir: Path) -> str:
    """Build the results section from the saved metrics JSON, if present."""
    path = project_dir / "reports" / "metrics.json"
    if not path.is_file():
        return (
            "Not run yet in this generated copy. Run `python src/train.py`; "
            "the real metrics will then be stored in `reports/metrics.json` and shown here after "
            "`python scripts/build_projects.py --readmes-only`.\n\n"
            "لم يُشغّل المشروع بعد؛ شغّل التدريب ثم أعد توليد README لعرض النتائج الحقيقية."
        )
    metrics = json.loads(path.read_text(encoding="utf-8"))
    run = metrics.get("final_test") or metrics.get("final_unsupervised") or {}
    lines = ["| Metric | Value |", "|---|---:|"]
    for key, value in run.items():
        if key in {"classes", "confusion_matrix", "Explained_Variance_Ratio", "params"}:
            continue
        if isinstance(value, (list, dict)) and key != "confusion_matrix":
            continue
        lines.append(f"| `{key}` | {_format_value(value)} |")
    summary_path = project_dir / "reports" / "training_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        lines.append("")
        lines.append(f"**Best hyperparameters / أفضل معلمات:** `{json.dumps(summary.get('best_params', {}), ensure_ascii=False)}`")
        if "best_cv_score" in summary:
            lines.append(f"**Best CV score / أفضل نتيجة تحقق متبادل:** `{summary['best_cv_score']:.4f}`")
    return "\n".join(lines) + "\n\nMetrics are computed on untouched data after tuning. المقاييس محسوبة بعد الضبط على بيانات لم يُستخدم لها التدريب."


def _profile_summary(project_dir: Path) -> str:
    """Summarise the downloaded dataset for the README."""
    profile_path = project_dir / "reports" / "eda_profile.json"
    frame = data.load_raw_dataset(project_dir)
    profile = eda.profile_dataset(frame)
    eda.save_json(profile, profile_path)
    missing = {k: v for k, v in profile["missing_values"].items() if v}
    target_info = profile.get("target_distribution") or profile.get("target_summary") or {}
    target_preview = ", ".join(f"{k}: {v}" for k, v in list(target_info.items())[:6])
    return (
        f"- Shape / الشكل: `{profile['shape']}`\n"
        f"- Numerical features / خصائص رقمية: `{profile['numerical_features']}`\n"
        f"- Categorical features / خصائص فئوية: `{profile['categorical_features']}`\n"
        f"- Missing values / قيم مفقودة: `{missing or 'none'}`\n"
        f"- Duplicate rows / صفوف مكررة: `{profile['duplicate_rows']}`\n"
        f"- IQR outliers / قيم شاذة حسب IQR: `{profile['outlier_counts_iqr']}`\n"
        f"- Target / الهدف ({profile['target_type']}): `{target_preview}`"
    )


def write_readme(spec: registry.DatasetSpec, project_dir: Path) -> None:
    """Write a complete bilingual educational README."""
    info = json.loads((project_dir / "data" / "raw" / "dataset_info.json").read_text(encoding="utf-8"))
    knowledge = KNOWLEDGE[spec.project_id]
    education = []
    for index, entry in enumerate(EDUCATION_LABELS, start=1):
        key, english_label = entry[0], entry[1]
        arabic_label = entry[2] if len(entry) > 2 else ""
        en, ar = knowledge[key]
        label = f"{english_label} / {arabic_label}" if arabic_label else english_label
        education.append(
            f"{index}. **{label}**\n   - EN: {en}\n   - AR: {ar}"
        )
    examples = knowledge["example"]
    if isinstance(examples, str):
        examples = (examples, "")
    examples = (examples[0], examples[1] if len(examples) > 1 else "")
    resources = knowledge["resources"]
    if isinstance(resources, str):
        resources = [(resources, "")]
    resource_lines = "\n".join(f"- [{title}]({url})" for title, url in resources)
    figure_note = {
        "regression": "Residual plots show whether errors are random; coefficient bars show signed effects. صور الأخطاء توضح إن كان النموذج منهجياً أم لا.",
        "classification": "The confusion matrix shows which class is confused; ROC/PR curves show threshold behaviour. المصفوفة توضح نوع الخطأ بينما المنحنيات توضح العتبة.",
        "clustering": "Cluster scatter and validation bars show geometry and internal quality; always inspect noise points. الرسم يوضح الشكل والمقاييس توضح الجودة الداخلية.",
        "dimensionality_reduction": "The 2D plot is qualitative; trustworthiness and explained variance are the numerical checks. الرسم نوعي والمقاييس الرقمية هي الدليل.",
    }[spec.category]
    original_url = (info.get("openml_details") or {}).get("original_data_url", "")
    source_block = (
        f"- Dataset / البيانات: **{info['dataset_name']}**\n"
        f"- Downloaded from / مُنزّلة من: [{info['source_url']}]({info['source_url']})\n"
        + (f"- Original source / المصدر الأصلي: [{original_url}]({original_url})\n" if original_url else "")
        + f"- Rows × columns / الصفوف × الأعمدة: {info['rows']} × {info['columns']}\n"
        f"- Target / الهدف: {info['target_description']}\n"
        f"- Acquisition / طريقة الجلب: `{info['source_kind']}` via an openly accessible API (no Kaggle credentials used).\n\n"
        f"**Why this dataset / لماذا هذه البيانات؟** {spec.why}"
    )
    pipeline_block = {
        "regression": "Pipeline: `ColumnTransformer(num: SimpleImputer→Scaler, cat: SimpleImputer→OneHotEncoder)` → `[PolynomialFeatures→Scaler for polynomial]` → regressor. Split first; GridSearchCV refits preprocessing in each fold.",
        "classification": "Pipeline: `ColumnTransformer(num: SimpleImputer→Scaler, cat: SimpleImputer→OneHotEncoder)` → classifier. Stratified split and StratifiedKFold CV.",
        "clustering": "Pipeline: `ColumnTransformer(num: SimpleImputer→Scaler, cat: OneHotEncoder)` → clustering estimator. No labels in `fit`; internal metrics select hyperparameters.",
        "dimensionality_reduction": "Pipeline: `preprocessor → transformer`. No labels in `fit`; explained variance / trustworthiness select and assess the embedding.",
    }[spec.category]
    run_block = f"""```powershell
cd {project_dir.relative_to(REPO_ROOT)}
python src\\data_loader.py
python src\\preprocessing.py
python src\\train.py
python src\\evaluate.py
python src\\visualization.py
jupyter notebook notebooks
```"""
    readme = f"""# {spec.algorithm} — {spec.project_id}

Bilingual educational project / مشروع تعليمي ثنائي اللغة. Algorithm names, Python functions and equations stay in English; Arabic explains the reasoning.

## 1. Project Overview / نظرة عامة
{knowledge['what'][0]}

{knowledge['what'][1]} المشروع يطبق دورة عمل كاملة من فهم المشكلة إلى تفسير النموذج.

## 2. Learning Objectives / أهداف التعلّم
- Understand when and why `{spec.algorithm}` is appropriate.
- Perform EDA, cleaning, preprocessing and feature engineering without leakage.
- Build and tune a scikit-learn Pipeline and interpret the result.
- فهم متى تستخدم الخوارزمية، وكيف تحمي البيانات من التسريب، وكيف تقرأ النتائج بشكل ناقد.

## 3. Dataset Source / مصدر البيانات
{source_block}

## 4. Problem Definition / تعريف المشكلة
{knowledge['problem'][0]}

{knowledge['problem'][1]} الهدف في ملف البيانات يسمى `target` دائماً؛ في المشاريع غير المشرفة يُستخدم للتقييم الخارجي فقط.

## 5. EDA Summary / ملخص التحليل الاستكشافي
{_profile_summary(project_dir)}

Figures are in `reports/figures/` with titles, labelled axes and explanations in the notebooks. الصور تحمل عناوين ومحاور واضحة وشروحاً داخل الدفتر الأول.

## 6. Preprocessing Steps / خطوات المعالجة
- Split before fitting any transformer (stratified for classification).
- Median imputation + scaling for numeric features; mode imputation + one-hot encoding for categorical ones.
- Deterministic feature engineering only; see notebook 02 and `src/preprocessing.py`.
- التقسيم أولاً، ثم تعلم التعويض والتحجيم والترميز من بيانات التدريب فقط.

## 7. Pipeline Architecture / بنية المسار
{pipeline_block}

## 8. Model Training / تدريب النموذج
- `random_state=42`; cross-validation via `StratifiedKFold` (classification) or `KFold` (regression).
- Hyperparameters are tuned through the Pipeline; see `reports/training_summary.json`.

## 9. Evaluation Results / نتائج التقييم
{_metrics_section(spec, project_dir)}
{figure_note}

## 10. Key Insights / رؤى رئيسية
- {spec.why}
- {knowledge['advantages'][0]}
- المعايير الجيدة لا تعني تلقائياً نموذجاً أفضل؛ راجع نوع الخطأ وتكلفته في المشكلة الحقيقية.

## 11. Limitations / القيود
- {knowledge['disadvantages'][0]}
- {spec.notes or 'Dataset-specific limitations are documented in the source metadata.'}
- {knowledge['mistakes'][0]}

## 12. How to Run the Project / طريقة التشغيل
{run_block}

## 13. References / مراجع
{resource_lines}
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [OpenML](https://www.openml.org/)

---

## Detailed Algorithm Education / شرح الخوارزمية بالتفصيل

{chr(10).join(education)}

### Simple example / مثال بسيط

```python
{examples[0]}
```

{(f"> {examples[1]}" + chr(10)) if examples[1] else ""}
### Python implementation in this repository / التنفيذ في هذا المستودع

```python
import sys
from pathlib import Path

repo_root = next(p for p in [Path.cwd(), *Path.cwd().parents]
                 if (p / "ml_playground" / "__init__.py").is_file())
sys.path.insert(0, str(repo_root))

from ml_playground import data, models, training

root = data.find_project_root()          # the algorithm project directory
frame = data.load_raw_dataset(root)
X_train, X_test, y_train, y_test = (
    __import__("ml_playground.preprocessing", fromlist=["load_split_files"])
    .load_split_files(root)
)
pipeline = models.build_supervised_pipeline("{spec.project_id}", X_train) \\
    if "{spec.category}" in {{"regression", "classification"}} \\
    else models.build_unsupervised_pipeline("{spec.project_id}", frame.drop(columns=["target"]))
print(type(pipeline.named_steps["model"]).__name__)
```

### Visual explanation / شرح بصري
{figure_note} Open `notebooks/01_Data_Understanding_and_EDA.ipynb` and `notebooks/04_Model_Interpretation.ipynb` for the actual figures and their interpretation.
"""
    (project_dir / "README.md").write_text(readme, encoding="utf-8")


def main() -> int:
    """Create or refresh all project files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readmes-only", action="store_true", help="Refresh README metrics only")
    args = parser.parse_args()
    for spec in registry.SPECS:
        project_dir = project_directory(spec)
        for sub in ("data/raw", "data/processed", "reports/figures", "models", "notebooks"):
            (project_dir / sub).mkdir(parents=True, exist_ok=True)
        if not args.readmes_only:
            write_project_json(spec, project_dir)
            write_sources(spec, project_dir)
            write_notebooks(spec, project_dir)
            (project_dir / "requirements.txt").write_text(
                "# Uses the repository-level dependency list.\n-r ../../requirements.txt\n",
                encoding="utf-8",
            )
        write_readme(spec, project_dir)
        print(f"[build] {spec.project_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
