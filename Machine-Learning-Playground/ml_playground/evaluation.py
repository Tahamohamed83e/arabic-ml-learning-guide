"""Problem-appropriate evaluation metrics and report persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.manifold import trustworthiness
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import label_binarize

from .preprocessing import save_json


def _jsonify(value: Any) -> Any:
    """Convert numpy values to plain Python for JSON serialisation."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_jsonify(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    return value


def regression_metrics(
    y_true: Any, y_pred: Any, n_features: int | None = None
) -> dict[str, float]:
    """MAE, MSE, RMSE, R² and adjusted R² for a regression model."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    n = len(y_true)
    p = n_features
    adjusted = None
    if p is not None and n - p - 1 > 0:
        adjusted = 1 - (1 - r2) * (n - 1) / (n - p - 1)
    return _jsonify(
        {
            "MAE": mae,
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "R2": r2,
            "Adjusted_R2": adjusted,
            "n_samples": n,
            "n_features": p,
        }
    )


def classification_metrics(
    y_true: Any, y_pred: Any, y_prob: Any | None = None
) -> dict[str, Any]:
    """Accuracy, precision, recall, F1, confusion matrix, ROC-AUC and PR-AUC.

    Weighted averages handle multiclass problems; binary positive-class
    metrics use the lexicographically second label as positive.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes = np.unique(np.concatenate([y_true, y_pred]))
    pos_label = classes[-1]
    metrics: dict[str, Any] = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision_weighted": precision_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "Recall_weighted": recall_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "F1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "classes": classes.tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
    }
    if len(classes) == 2:
        metrics["Precision_positive"] = precision_score(
            y_true, y_pred, pos_label=pos_label, zero_division=0
        )
        metrics["Recall_positive"] = recall_score(
            y_true, y_pred, pos_label=pos_label, zero_division=0
        )
        metrics["F1_positive"] = f1_score(
            y_true, y_pred, pos_label=pos_label, zero_division=0
        )
    if y_prob is not None:
        prob = np.asarray(y_prob)
        if prob.ndim == 1:
            positive_col = 1 if len(classes) == 2 else 0
            score = prob
        else:
            positive_col = int(np.where(classes == pos_label)[0][0])
            score = prob[:, positive_col]
        try:
            if len(classes) == 2:
                metrics["ROC_AUC"] = roc_auc_score(
                    (y_true == pos_label).astype(int), score
                )
                metrics["PR_AUC"] = average_precision_score(
                    (y_true == pos_label).astype(int), score
                )
            else:
                binarized = label_binarize(y_true, classes=classes)
                metrics["ROC_AUC_OVR_weighted"] = roc_auc_score(
                    binarized, prob, average="weighted", multi_class="ovr"
                )
                metrics["PR_AUC_macro"] = average_precision_score(
                    binarized, prob, average="macro"
                )
        except ValueError as exc:  # e.g. probability matrix from a different class order
            metrics["AUC_error"] = str(exc)
    return _jsonify(metrics)


def clustering_metrics(features: Any, labels: Any) -> dict[str, float]:
    """Silhouette, Davies-Bouldin and Calinski-Harabasz scores."""
    X = np.asarray(features, dtype=float)
    labels = np.asarray(labels)
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(X):
        return _jsonify(
            {
                "Silhouette": None,
                "Davies_Bouldin": None,
                "Calinski_Harabasz": None,
                "n_clusters": int(len(unique)),
                "warning": "Need at least 2 and at most n_samples-1 clusters.",
            }
        )
    return _jsonify(
        {
            "Silhouette": silhouette_score(X, labels),
            "Davies_Bouldin": davies_bouldin_score(X, labels),
            "Calinski_Harabasz": calinski_harabasz_score(X, labels),
            "n_clusters": int(len(unique)),
            "n_noise_points": int(np.sum(labels == -1)),
        }
    )


def dimred_metrics(
    X_original: Any, embedding: Any, labels: Any | None = None, model: Any | None = None
) -> dict[str, Any]:
    """Explained variance (PCA) and local-neighbourhood preservation."""
    X = np.asarray(X_original, dtype=float)
    Z = np.asarray(embedding, dtype=float)
    k = min(10, max(2, len(X) // 2))
    result: dict[str, Any] = {
        "Trustworthiness_10": trustworthiness(X, Z, n_neighbors=k),
        "original_dimensions": X.shape[1],
        "embedding_dimensions": Z.shape[1],
    }
    if model is not None and hasattr(model, "explained_variance_ratio_"):
        ratios = np.asarray(model.explained_variance_ratio_)
        result["Explained_Variance_Ratio"] = ratios.tolist()
        result["Cumulative_Explained_Variance"] = float(ratios.sum())
    if labels is not None:
        labels = np.asarray(labels)
        neighbour_ids = NearestNeighbors(n_neighbors=min(k + 1, len(X))).fit(Z).kneighbors(
            Z, return_distance=False
        )[:, 1:]
        agreement = np.mean(
            [np.mean(labels[row] == labels[i]) for i, row in enumerate(neighbour_ids)]
        )
        result["Neighbor_Label_Agreement"] = float(agreement)
    return _jsonify(result)


def save_metrics(project_root: Path | str, run_name: str, metrics: dict[str, Any]) -> Path:
    """Merge a run's metrics into ``reports/metrics.json``."""
    root = Path(project_root)
    report_path = root / "reports" / "metrics.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if report_path.is_file():
        existing = json.loads(report_path.read_text(encoding="utf-8"))
    existing[run_name] = _jsonify(metrics)
    save_json(existing, report_path)
    return report_path
