"""Fact extraction for the Arabic guide.

The functions here read the repository's own artefacts. They never embed
measured values: rows, metrics, parameters and figure names all come from
``dataset_info.json``, ``metrics.json``, ``training_summary.json`` and the
actual ``reports/figures`` directory.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
GUIDE_DIR = REPO_ROOT / "06_Arabic_ML_Learning_Guide"

CATEGORY_FOLDER = {
    "regression": "01_Regression",
    "classification": "02_Classification",
    "clustering": "03_Clustering",
    "dimensionality_reduction": "04_Dimensionality_Reduction",
}

CATEGORY_AR = {
    "regression": "الانحدار (Regression)",
    "classification": "التصنيف (Classification)",
    "clustering": "التجميع (Clustering)",
    "dimensionality_reduction": "تقليل الأبعاد (Dimensionality Reduction)",
}

HEADLINE_METRIC = {
    "regression": "R2",
    "classification": "F1_weighted",
    "clustering": "Silhouette",
    "dimensionality_reduction": "Trustworthiness_10",
}

SCORING = {
    "regression": "neg_root_mean_squared_error (KFold, 5 folds)",
    "classification": "f1_weighted (StratifiedKFold, 5 folds)",
    "clustering": "Silhouette (manual grid search, labels external only)",
    "dimensionality_reduction": "Trustworthiness_10 + 0.25 * Neighbor_Label_Agreement (manual grid search)",
}

PIPELINE = {
    "r01_linear_regression": "ColumnTransformer → LinearRegression",
    "r02_polynomial_regression": "ColumnTransformer → PolynomialFeatures → StandardScaler → LinearRegression",
    "r03_ridge_regression": "ColumnTransformer → Ridge",
    "r04_lasso_regression": "ColumnTransformer → Lasso",
    "r05_elasticnet_regression": "ColumnTransformer → ElasticNet",
    "c01_logistic_regression": "ColumnTransformer → LogisticRegression",
    "c02_knn": "ColumnTransformer → KNeighborsClassifier",
    "c03_svm": "ColumnTransformer → SVC(probability=True)",
    "c04_decision_tree": "ColumnTransformer → DecisionTreeClassifier",
    "c05_random_forest": "ColumnTransformer → RandomForestClassifier(n_estimators=200)",
    "c06_naive_bayes": "ColumnTransformer → BernoulliNB",
    "c07_gradient_boosting": "ColumnTransformer → GradientBoostingClassifier",
    "k01_kmeans": "ColumnTransformer → KMeans(n_init=10)",
    "k02_dbscan": "ColumnTransformer → DBSCAN",
    "k03_hierarchical": "ColumnTransformer → AgglomerativeClustering",
    "d01_pca": "ColumnTransformer → PCA",
    "d02_tsne": "ColumnTransformer → TSNE(init='pca', learning_rate='auto')",
    "d03_umap": "ColumnTransformer → umap.UMAP (requires umap-learn)",
}

ROBUST_PROJECTS = {
    "r02_polynomial_regression",
    "r03_ridge_regression",
    "r04_lasso_regression",
    "r05_elasticnet_regression",
    "c03_svm",
    "c05_random_forest",
    "c07_gradient_boosting",
    "k02_dbscan",
    "k03_hierarchical",
}


def read_json(path: Path) -> dict[str, Any]:
    """Return an empty dict when an optional artefact is absent."""
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def project_root(spec: Any) -> Path:
    return REPO_ROOT / CATEGORY_FOLDER[spec.category] / spec.project_id


def rel_link(target: Path) -> str:
    """Markdown link target relative to the guide directory (POSIX separators)."""
    return Path(os.path.relpath(target, GUIDE_DIR)).as_posix()


def format_value(value: Any) -> str:
    """Render JSON values exactly, in a compact readable form."""
    if value is None:
        return "null"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return json.dumps(value, ensure_ascii=False)


def load_facts(spec: Any) -> dict[str, Any]:
    """Collect all displayed facts for one project from saved artefacts."""
    root = project_root(spec)
    info = read_json(root / "data" / "raw" / "dataset_info.json")
    metrics_all = read_json(root / "reports" / "metrics.json")
    metrics = metrics_all.get("final_test") or metrics_all.get("final_unsupervised") or {}
    summary = read_json(root / "reports" / "training_summary.json")
    figures_dir = root / "reports" / "figures"
    figures = (
        sorted(p for p in figures_dir.glob("*.png")) if figures_dir.is_dir() else []
    )
    openml = info.get("openml_details") or {}
    feature_columns = info.get("feature_columns") or []
    best_params = summary.get("best_params") or {}
    score = summary.get("best_cv_score")
    score_key = "best_cv_score"
    if score is None:
        score = summary.get("best_selection_score")
        score_key = "best_selection_score"
    return {
        "spec": spec,
        "root": root,
        "info": info,
        "metrics_all": metrics_all,
        "metrics": metrics,
        "summary": summary,
        "figures": figures,
        "dataset_name": info.get("dataset_name", ""),
        "source_url": info.get("source_url", spec.public_url or ""),
        "openml_id": openml.get("id"),
        "rows": info.get("rows"),
        "columns": info.get("columns"),
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "target_column": info.get("target_column", "target"),
        "target_description": info.get("target_description", spec.target_description),
        "why": info.get("why_appropriate", spec.why),
        "notes": info.get("notes", spec.notes),
        "metrics": metrics,
        "headline": HEADLINE_METRIC[spec.category],
        "headline_value": metrics.get(HEADLINE_METRIC[spec.category]),
        "best_params": best_params,
        "score": score,
        "score_key": score_key,
        "pipeline": PIPELINE[spec.project_id],
        "scaler": "RobustScaler" if spec.project_id in ROBUST_PROJECTS else "StandardScaler",
        "scoring": SCORING[spec.category],
        "readme": rel_link(root / "README.md"),
        "dataset_info": rel_link(root / "data" / "raw" / "dataset_info.json"),
        "metrics_file": rel_link(root / "reports" / "metrics.json"),
        "summary_file": rel_link(root / "reports" / "training_summary.json"),
        "figure_links": [rel_link(p) for p in figures],
    }


def metric_lines(metrics: dict[str, Any]) -> list[str]:
    """Human-readable lines for compact display, preserving exact values."""
    lines = []
    for key, value in metrics.items():
        if key in {"classes", "confusion_matrix", "Explained_Variance_Ratio"}:
            lines.append(f"- `{key}`: {format_value(value)}")
        else:
            lines.append(f"- `{key}`: {format_value(value)}")
    return lines
