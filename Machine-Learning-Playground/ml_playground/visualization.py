"""Model diagnostics and interpretation plots with meaningful labels."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

from .eda import save_figure

sns.set_theme(style="whitegrid", context="notebook")


def plot_confusion_matrix(cm: Any, classes: Any, path: Path | str, title: str) -> Path:
    """Plot a confusion matrix with counts and class labels."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        np.asarray(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[str(c) for c in classes],
        yticklabels=[str(c) for c in classes],
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    return save_figure(fig, Path(path))


def plot_probability_curves(
    y_true: Any, y_prob: Any, class_labels: Any, figures_dir: Path | str
) -> list[Path]:
    """Plot ROC and Precision-Recall curves for binary problems."""
    figures = Path(figures_dir)
    classes = np.asarray(class_labels)
    if classes.size != 2 or np.asarray(y_prob).ndim != 2:
        return []
    positive = (np.asarray(y_true) == classes[-1]).astype(int)
    scores = np.asarray(y_prob)[:, -1]
    fpr, tpr, _ = roc_curve(positive, scores)
    precision, recall, _ = precision_recall_curve(positive, scores)
    paths = []
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(fpr, tpr, label="ROC curve", color="#2a6f97")
    ax.plot([0, 1], [0, 1], "--", label="Random baseline", color="grey")
    ax.set_title(f"ROC Curve (positive class: {classes[-1]})")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    paths.append(save_figure(fig, figures / "roc_curve.png"))
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot(recall, precision, label="PR curve", color="#e76f51")
    ax.axhline(positive.mean(), ls="--", color="grey", label="Baseline = prevalence")
    ax.set_title(f"Precision-Recall Curve (positive class: {classes[-1]})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    paths.append(save_figure(fig, figures / "pr_curve.png"))
    return paths


def plot_regression_diagnostics(
    y_true: Any, y_pred: Any, figures_dir: Path | str
) -> list[Path]:
    """Predicted vs actual, residual distribution and residual-vs-fitted plots."""
    figures = Path(figures_dir)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    residuals = y_true - y_pred
    paths = []
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(y_true, y_pred, alpha=0.55, color="#2a6f97")
    limits = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(limits, limits, "--", color="#c1121f", label="Perfect prediction")
    ax.set_title("Predicted vs Actual Values")
    ax.set_xlabel("Actual target")
    ax.set_ylabel("Predicted target")
    ax.legend()
    paths.append(save_figure(fig, figures / "predicted_vs_actual.png"))

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(residuals, kde=True, ax=ax, color="#8ecae6")
    ax.set_title("Residual Distribution")
    ax.set_xlabel("Residual (actual - predicted)")
    ax.set_ylabel("Count")
    paths.append(save_figure(fig, figures / "residual_distribution.png"))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(y_pred, residuals, alpha=0.55, color="#e76f51")
    ax.axhline(0, color="black", lw=1)
    ax.set_title("Residuals vs Fitted Values")
    ax.set_xlabel("Predicted target")
    ax.set_ylabel("Residual")
    paths.append(save_figure(fig, figures / "residuals_vs_fitted.png"))
    return paths


def plot_feature_importance(
    names: list[str], values: Any, path: Path | str, title: str
) -> Path:
    """Horizontal bar chart of the top 20 absolute coefficients/importances."""
    values = np.asarray(values).ravel()
    names = list(names)
    if len(names) < len(values):
        names += [f"transformed_{i}" for i in range(len(values) - len(names))]
    names = names[: len(values)]
    order = np.argsort(np.abs(values))[-20:][::-1]
    frame = pd.DataFrame(
        {"feature": [names[i] for i in order], "value": values[order]}
    )
    fig, ax = plt.subplots(figsize=(8, max(4, 0.4 * len(frame))))
    sns.barplot(data=frame, x="value", y="feature", ax=ax, color="#457b9d")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel("Absolute effect / importance (signed value shown)")
    ax.set_ylabel("Feature")
    return save_figure(fig, Path(path))


def plot_clustering_results(
    transformed: Any, labels: Any, metrics: dict[str, Any], figures_dir: Path | str
) -> list[Path]:
    """2D cluster scatter plus a bar chart of internal validation metrics."""
    figures = Path(figures_dir)
    X = np.asarray(transformed, dtype=float)
    labels = np.asarray(labels)
    paths = []
    fig, ax = plt.subplots(figsize=(6, 5))
    scatter = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=22, alpha=0.75)
    ax.set_title(f"Clusters in first two transformed dimensions ({len(np.unique(labels))} labels)")
    ax.set_xlabel("Component 1 (scaled/preprocessed)")
    ax.set_ylabel("Component 2 (scaled/preprocessed)")
    legend = ax.legend(*scatter.legend_elements(), title="Cluster label")
    ax.add_artist(legend)
    paths.append(save_figure(fig, figures / "cluster_scatter.png"))
    values = {
        key: metrics[key]
        for key in ("Silhouette", "Davies_Bouldin", "Calinski_Harabasz")
        if metrics.get(key) is not None
    }
    if values:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(x=list(values), y=list(values.values()), ax=ax, color="#90be6d")
        ax.set_title("Internal Clustering Validation Metrics (higher is better except Davies-Bouldin)")
        ax.set_xlabel("Metric")
        ax.set_ylabel("Score")
        paths.append(save_figure(fig, figures / "clustering_metrics.png"))
    return paths


def plot_dimred_results(
    embedding: Any, labels: Any, figures_dir: Path | str, title: str
) -> Path:
    """Colour 2D embedding by class for qualitative neighbourhood assessment."""
    figures = Path(figures_dir)
    Z = np.asarray(embedding, dtype=float)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    scatter = ax.scatter(Z[:, 0], Z[:, 1], c=np.asarray(labels), cmap="tab10", s=14, alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    handles, _ = scatter.legend_elements(prop="colors", alpha=0.8)
    if len(handles) <= 12:
        ax.legend(handles, [str(c) for c in np.unique(labels)], title="Label", fontsize=8)
    return save_figure(fig, figures / "embedding_2d.png")


def plot_explained_variance(ratios: Any, path: Path | str) -> Path:
    """Scree plot of PCA explained variance ratio per component."""
    ratios = np.asarray(ratios, dtype=float)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(np.arange(1, len(ratios) + 1), ratios, color="#5e60ce", label="Individual")
    ax.plot(
        np.arange(1, len(ratios) + 1),
        np.cumsum(ratios),
        marker="o",
        color="#c1121f",
        label="Cumulative",
    )
    ax.set_title("PCA Explained Variance Ratio")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Explained variance ratio")
    ax.legend()
    return save_figure(fig, Path(path))


def plot_tuning_results(
    results: list[dict[str, Any]], path: Path | str, title: str
) -> Path:
    """Bar chart of unsupervised tuning scores per parameter combination."""
    labels = [", ".join(f"{k}={v}" for k, v in row["params"].items()) for row in results]
    scores = [row["selection_score"] for row in results]
    fig, ax = plt.subplots(figsize=(9, max(4, 0.45 * len(labels))))
    sns.barplot(x=scores, y=labels, ax=ax, color="#457b9d")
    ax.set_title(title)
    ax.set_xlabel("Selection score (higher is better)")
    ax.set_ylabel("Hyperparameters")
    return save_figure(fig, Path(path))
