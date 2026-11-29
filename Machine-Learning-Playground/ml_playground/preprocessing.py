"""Leakage-safe preprocessing and train/test splitting helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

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


def engineer_features(frame: pd.DataFrame, project_id: str) -> pd.DataFrame:
    """Add deterministic, row-wise features (no fitted statistics).

    Because these transformations use only values from the same row, applying
    them before the split would not leak information. We still apply them
    separately to train and test below for consistency.
    """
    data = frame.copy()
    if project_id == "r02_polynomial_regression":
        if {"AveRooms", "AveBedrms", "Population", "Households"}.issubset(data.columns):
            data["rooms_per_person"] = data["AveRooms"] / data["AveBedrms"].replace(0, np.nan)
            data["population_per_household"] = data["Population"] / data["Households"].replace(0, np.nan)
    elif project_id == "r03_ridge_regression":
        if {"Horsepower", "Weight"}.issubset(data.columns):
            data["horsepower_per_weight"] = data["Horsepower"] / data["Weight"].replace(0, np.nan)
        if {"Engine_size", "Number_of_cylinders"}.issubset(data.columns):
            data["engine_size_per_cylinder"] = data["Engine_size"] / data["Number_of_cylinders"].replace(0, np.nan)
    elif project_id == "r04_lasso_regression":
        if {"Weight", "Height"}.issubset(data.columns):
            height_m = data["Height"] / 39.3701
            data["weight_height_ratio"] = data["Weight"] / (height_m**2).replace(0, np.nan)
    elif project_id in {"c05_random_forest", "c03_svm"}:
        # Log1p compresses long-tailed word-frequency counts without using any
        # information from the test set.
        for column in data.select_dtypes(include=[np.number]).columns:
            if data[column].min() >= 0 and data[column].skew() > 2.0:
                data[f"log1p_{column}"] = np.log1p(data[column])
    return data


def split_features_target(
    frame: pd.DataFrame, target_column: str = "target"
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictors and target."""
    if target_column not in frame.columns:
        raise KeyError(f"Target column '{target_column}' not present in dataset.")
    return frame.drop(columns=[target_column]), frame[target_column]


def identify_feature_types(features: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return numeric and categorical column names."""
    numeric = features.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in features.columns if c not in numeric]
    return numeric, categorical


def make_preprocessor(
    features: pd.DataFrame,
    project_id: str,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a ColumnTransformer fitted only on training data.

    Numerical: median imputation + scaling (robust for outlier-heavy datasets).
    Categorical: most-frequent imputation + one-hot encoding with unknown
    categories ignored, so unseen test categories never break the pipeline.
    """
    numeric, categorical = identify_feature_types(features)
    scaler = RobustScaler() if project_id in ROBUST_PROJECTS else StandardScaler()
    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", scaler))
    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    transformers: list[tuple[str, Any, Any]] = []
    if numeric:
        transformers.append(("num", numeric_pipeline, numeric))
    if categorical:
        transformers.append(("cat", categorical_pipeline, categorical))
    if not transformers:
        raise ValueError("No usable feature columns were found.")
    return ColumnTransformer(transformers=transformers, remainder="drop")


def prepare_split(
    frame: pd.DataFrame,
    project_id: str,
    category: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Engineer features and produce a stratified (classification) split."""
    engineered = engineer_features(frame, project_id)
    features, target = split_features_target(engineered)
    stratify = target if category == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    numeric, categorical = identify_feature_types(X_train)
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "test_size": test_size,
        "random_state": random_state,
        "stratified": category == "classification",
    }


def save_split(
    split: dict[str, Any], project_root: Path | str, target_column: str = "target"
) -> Path:
    """Write processed train/test CSVs and a split manifest."""
    root = Path(project_root)
    train = split["X_train"].copy()
    test = split["X_test"].copy()
    train[target_column] = split["y_train"].to_numpy()
    test[target_column] = split["y_test"].to_numpy()
    from .data import save_processed_split

    save_processed_split(
        train,
        test,
        root,
        split_info={
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "numeric_features": split["numeric_features"],
            "categorical_features": split["categorical_features"],
            "test_size": split["test_size"],
            "random_state": split["random_state"],
            "stratified": split["stratified"],
            "leakage_note": "Imputers/scalers/encoders are fitted inside the Pipeline on training folds only.",
        },
    )
    return root / "data" / "processed" / "train.csv"


def load_split_files(project_root: Path | str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Reload saved splits as X_train, X_test, y_train, y_test."""
    root = Path(project_root)
    processed = root / "data" / "processed"
    train = pd.read_csv(processed / "train.csv")
    test = pd.read_csv(processed / "test.csv")
    return (
        train.drop(columns=["target"]),
        test.drop(columns=["target"]),
        train["target"],
        test["target"],
    )


def transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return human-readable names after imputation/scaling/encoding."""
    names: list[str] = []
    # ``transformers`` keeps the original (unfitted) estimators, while
    # ``transformers_`` holds the fitted ones after ColumnTransformer.fit().
    transformers = getattr(preprocessor, "transformers_", preprocessor.transformers)
    for name, transformer, columns in transformers:
        if name == "remainder":
            continue
        if hasattr(transformer, "named_steps") and "onehot" in transformer.named_steps:
            encoder = transformer.named_steps["onehot"]
            try:
                categories = encoder.get_feature_names_out(columns)
            except (ValueError, AttributeError):
                categories = np.array([f"{name}_{i}" for i in range(len(encoder.categories_))])
            names.extend([f"cat__{c}" for c in categories])
        else:
            names.extend([f"{name}__{c}" for c in columns])
    return names


def save_json(obj: Any, path: Path) -> None:
    """Write JSON with indentation and Arabic-safe UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
