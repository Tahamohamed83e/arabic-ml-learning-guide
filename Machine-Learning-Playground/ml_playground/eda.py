"""Exploratory data analysis helpers with explicit, labelled visualisations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .preprocessing import save_json

sns.set_theme(style="whitegrid", context="notebook")


def _jsonify(value: Any) -> Any:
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


def numerical_outlier_counts(frame: pd.DataFrame, columns: list[str]) -> dict[str, int]:
    """Count IQR-rule outliers per numerical column."""
    counts: dict[str, int] = {}
    for column in columns:
        series = pd.to_numeric(frame[column], errors="coerce").dropna()
        if series.empty:
            continue
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        counts[column] = int(
            ((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum()
        )
    return counts


def profile_dataset(frame: pd.DataFrame, target: str = "target") -> dict[str, Any]:
    """Compute a thorough, JSON-serialisable EDA profile."""
    numeric_all = frame.select_dtypes(include=[np.number]).columns.tolist()
    numeric = [c for c in numeric_all if c != target]
    categorical = [c for c in frame.columns if c not in numeric_all]
    profile: dict[str, Any] = {
        "shape": list(frame.shape),
        "dtypes": {str(k): str(v) for k, v in frame.dtypes.items()},
        "missing_values": {str(k): int(v) for k, v in frame.isna().sum().items()},
        "duplicate_rows": int(frame.duplicated().sum()),
        "numerical_summary": json.loads(frame[numeric].describe().to_json()) if numeric else {},
        "categorical_summary": (
            json.loads(frame[categorical].describe().to_json()) if categorical else {}
        ),
        "numerical_features": numeric,
        "categorical_features": categorical,
        "outlier_counts_iqr": numerical_outlier_counts(frame, numeric),
    }
    target_series = frame[target]
    if pd.api.types.is_numeric_dtype(target_series) and target_series.nunique() > 10:
        profile["target_summary"] = json.loads(target_series.describe().to_json())
        profile["target_type"] = "continuous"
    else:
        profile["target_distribution"] = {
            str(k): int(v) for k, v in target_series.value_counts().items()
        }
        profile["target_type"] = "categorical"
    if numeric:
        correlation_columns = numeric + ([target] if target in numeric_all else [])
        corr = frame[correlation_columns].corr(numeric_only=True)
        profile["correlation_matrix"] = json.loads(corr.to_json())
        if target in correlation_columns:
            profile["top_target_correlations"] = (
                corr[target].drop(target).abs().sort_values(ascending=False).head(8).to_dict()
            )
    return _jsonify(profile)


def save_figure(fig: plt.Figure, path: Path) -> Path:
    """Save a labelled figure and release matplotlib memory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_eda(frame: pd.DataFrame, figures_dir: Path | str, category: str) -> list[Path]:
    """Create the standard EDA figure set for any project dataset."""
    figures = Path(figures_dir)
    figures.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    target = frame["target"]
    numeric = frame.select_dtypes(include=[np.number]).columns.drop(
        "target", errors="ignore"
    ).tolist()
    categorical = [c for c in frame.columns if c != "target" and c not in numeric]

    # 1. Target distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    if pd.api.types.is_numeric_dtype(target) and target.nunique() > 10:
        sns.histplot(target, kde=True, ax=ax, color="#2a6f97")
        ax.set_title("Target Distribution (continuous)")
        ax.set_xlabel("target")
        ax.set_ylabel("Count")
    else:
        counts = target.astype(str).value_counts()
        sns.barplot(x=counts.index, y=counts.values, ax=ax, color="#2a6f97")
        ax.set_title("Target Distribution (classes)")
        ax.set_xlabel("Target class")
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=35)
    paths.append(save_figure(fig, figures / "01_target_distribution.png"))

    # 2. Missing values
    missing = frame.isna().sum()
    if missing.any():
        fig, ax = plt.subplots(figsize=(8, 4))
        missing[missing > 0].sort_values(ascending=False).plot(kind="bar", ax=ax, color="#c1121f")
        ax.set_title("Missing Values per Feature")
        ax.set_xlabel("Feature")
        ax.set_ylabel("Number of missing values")
        paths.append(save_figure(fig, figures / "02_missing_values.png"))

    # 3. Numerical distributions
    if numeric:
        n = min(len(numeric), 12)
        cols = 3
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(14, 3.2 * rows))
        axes = np.atleast_1d(axes).ravel()
        for ax, column in zip(axes, numeric[:n]):
            sns.histplot(frame[column].dropna(), kde=True, ax=ax, color="#457b9d")
            ax.set_title(f"Distribution: {column}")
            ax.set_xlabel(column)
            ax.set_ylabel("Count")
        for ax in axes[n:]:
            ax.axis("off")
        paths.append(save_figure(fig, figures / "03_numerical_distributions.png"))

        # 4. Boxplots for outlier investigation
        fig, axes = plt.subplots(rows, cols, figsize=(14, 3.2 * rows))
        axes = np.atleast_1d(axes).ravel()
        for ax, column in zip(axes, numeric[:n]):
            sns.boxplot(x=frame[column].dropna(), ax=ax, color="#a8dadc")
            ax.set_title(f"Boxplot: {column}")
            ax.set_xlabel(column)
        for ax in axes[n:]:
            ax.axis("off")
        paths.append(save_figure(fig, figures / "04_numerical_boxplots.png"))

    # 5. Categorical counts
    if categorical:
        n = min(len(categorical), 8)
        cols = 2
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(12, 3.5 * rows))
        axes = np.atleast_1d(axes).ravel()
        for ax, column in zip(axes, categorical[:n]):
            counts = frame[column].astype(str).value_counts().head(8)
            sns.barplot(x=counts.values, y=counts.index, ax=ax, color="#e9c46a")
            ax.set_title(f"Categories: {column}")
            ax.set_xlabel("Count")
            ax.set_ylabel(column)
        for ax in axes[n:]:
            ax.axis("off")
        paths.append(save_figure(fig, figures / "05_categorical_counts.png"))

    # 6. Correlation heatmap
    if len(numeric) >= 2:
        corr = frame[numeric].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(min(12, 0.7 * len(numeric) + 3), min(10, 0.7 * len(numeric) + 2)))
        sns.heatmap(corr, annot=False, cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Numerical Feature Correlation Heatmap")
        paths.append(save_figure(fig, figures / "06_correlation_heatmap.png"))

    # 7. Feature-target relationships (top absolute correlations for numeric
    # targets; first numeric features for categorical targets). Correlation is
    # undefined for string labels, so we never index a numeric correlation
    # matrix with a categorical column.
    if numeric:
        if pd.api.types.is_numeric_dtype(target) and target.nunique() > 10:
            correlations = (
                frame[numeric + ["target"]].corr(numeric_only=True)["target"]
                .drop("target", errors="ignore")
                .abs()
                .sort_values(ascending=False)
            )
            top = correlations.head(4).index.tolist()
        else:
            top = numeric[:4]
        fig, axes = plt.subplots(1, len(top), figsize=(4 * len(top), 4))
        axes = np.atleast_1d(axes)
        for ax, column in zip(axes, top):
            if pd.api.types.is_numeric_dtype(target) and target.nunique() > 10:
                ax.scatter(frame[column], target, alpha=0.45, color="#2a6f97")
                ax.set_ylabel("target")
            else:
                sns.boxplot(x=target.astype(str), y=frame[column], ax=ax, color="#90be6d")
                ax.set_xlabel("Target class")
                ax.set_ylabel(column)
                ax.tick_params(axis="x", rotation=35)
            ax.set_title(f"{column} vs target")
        paths.append(save_figure(fig, figures / "07_feature_target_relationships.png"))

    # 8. Pairplot only when computationally reasonable
    if 2 <= len(numeric) <= 6 and len(frame) <= 1200:
        sample = frame[numeric + ["target"]].sample(
            n=min(len(frame), 400), random_state=42
        )
        grid = sns.pairplot(sample, hue="target" if target.nunique() <= 8 else None,
                            corner=True, diag_kind="hist", plot_kws={"alpha": 0.6})
        grid.figure.suptitle("Pairplot Sample (400 rows)", y=1.02)
        paths.append(save_figure(grid.figure, figures / "08_pairplot_sample.png"))

    return paths
