"""Model tuning and training utilities."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any

import joblib
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold

from .evaluation import clustering_metrics, dimred_metrics
from .models import scoring_for


def tune_supervised(
    pipeline: Any,
    param_grid: dict[str, list[Any]],
    X_train: Any,
    y_train: Any,
    category: str,
    cv_folds: int = 5,
    random_state: int = 42,
) -> GridSearchCV:
    """Tune a supervised pipeline with cross-validation, refitting the best model.

    The preprocessor is part of the pipeline, so imputation/scaling/encoding is
    fitted inside each CV fold. This is the central leakage-prevention rule.
    """
    cv = (
        StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        if category == "classification"
        else KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    )
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scoring_for(category),
        cv=cv,
        n_jobs=1,
        refit=True,
        return_train_score=True,
    )
    search.fit(X_train, y_train)
    return search


def _grid_rows(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Convert a parameter grid into a list of dictionaries."""
    keys = list(grid)
    return [dict(zip(keys, values)) for values in product(*(grid[k] for k in keys))]


def tune_unsupervised_manual(
    pipeline: Any,
    X: Any,
    y: Any | None,
    category: str,
    param_grid: dict[str, list[Any]],
) -> tuple[Any, dict[str, Any], list[dict[str, Any]]]:
    """Tune unsupervised pipelines by an unsupervised selection score.

    GridSearchCV cannot score clustering/embedding models without ground truth
    in ``estimator.score``, so candidates are compared explicitly with
    Silhouette (clustering) or Trustworthiness + label agreement (dimred).
    Ground-truth labels are used only for reporting, never for fitting.
    """
    results: list[dict[str, Any]] = []
    best_pipeline: Any | None = None
    best_params: dict[str, Any] = {}
    best_score = -float("inf")
    for params in _grid_rows(param_grid):
        candidate = clone(pipeline)
        candidate.set_params(**params)
        if category == "clustering":
            candidate.fit(X)
            model = candidate.named_steps["model"]
            X_transformed = candidate.named_steps["preprocessor"].transform(X)
            metrics = clustering_metrics(X_transformed, model.labels_)
            score = metrics.get("Silhouette") or -float("inf")
        else:
            X_transformed = candidate.named_steps["preprocessor"].fit_transform(X)
            model = candidate.named_steps["model"]
            embedding = (
                model.fit_transform(X_transformed)
                if hasattr(model, "fit_transform")
                else model.fit(X_transformed).embedding_
            )
            metrics = dimred_metrics(X_transformed, embedding, y, model=model)
            score = metrics["Trustworthiness_10"] + 0.25 * metrics.get(
                "Neighbor_Label_Agreement", 0.0
            )
        row = {"params": params, "selection_score": float(score), **metrics}
        results.append(row)
        if score > best_score:
            best_score = score
            best_params = params
            best_pipeline = candidate
    if best_pipeline is None:
        raise RuntimeError("No unsupervised candidates were evaluated.")
    results.sort(key=lambda row: row["selection_score"], reverse=True)
    return best_pipeline, best_params, results


def fit_unsupervised_pipeline(
    pipeline: Any, X: Any, category: str
) -> tuple[Any, Any, Any]:
    """Fit a pipeline and return (pipeline, transformed_features, labels_or_embedding)."""
    if category == "clustering":
        pipeline.fit(X)
        transformed = pipeline.named_steps["preprocessor"].transform(X)
        labels = pipeline.named_steps["model"].labels_
        return pipeline, transformed, labels
    transformed = pipeline.named_steps["preprocessor"].fit_transform(X)
    model = pipeline.named_steps["model"]
    embedding = (
        model.fit_transform(transformed)
        if hasattr(model, "fit_transform")
        else model.fit(transformed).embedding_
    )
    return pipeline, transformed, embedding


def output_from_fitted(
    pipeline: Any, features: Any, category: str
) -> tuple[Any, Any, Any]:
    """Extract transformed features and labels/embedding from a fitted pipeline."""
    transformed = pipeline.named_steps["preprocessor"].transform(features)
    model = pipeline.named_steps["model"]
    if category == "clustering":
        return pipeline, transformed, model.labels_
    if hasattr(model, "transform"):
        embedding = model.transform(transformed)
    else:  # pragma: no cover - TSNE/UMAP/PCA expose transform in supported versions
        embedding = model.embedding_
    return pipeline, transformed, embedding


def save_model(model: Any, project_root: Path | str, filename: str = "model.joblib") -> Path:
    """Serialise a fitted pipeline into the project's models/ directory."""
    root = Path(project_root)
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / filename
    joblib.dump(model, path, compress=3)
    return path


def load_model(project_root: Path | str, filename: str = "model.joblib") -> Any:
    """Load a fitted pipeline from the project's models/ directory."""
    return joblib.load(Path(project_root) / "models" / filename)
