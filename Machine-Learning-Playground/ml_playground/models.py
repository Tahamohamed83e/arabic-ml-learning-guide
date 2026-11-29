"""Estimator factories, pipelines and hyperparameter grids."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.manifold import TSNE
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import make_preprocessor


def get_estimator(project_id: str, random_state: int = 42) -> Any:
    """Return the algorithm-specific estimator for a project."""
    estimators: dict[str, Any] = {
        "r01_linear_regression": LinearRegression(),
        "r02_polynomial_regression": LinearRegression(),
        "r03_ridge_regression": Ridge(random_state=random_state),
        "r04_lasso_regression": Lasso(max_iter=10000, random_state=random_state),
        "r05_elasticnet_regression": ElasticNet(max_iter=10000, random_state=random_state),
        "c01_logistic_regression": LogisticRegression(max_iter=2000, random_state=random_state),
        "c02_knn": KNeighborsClassifier(),
        "c03_svm": SVC(probability=True, random_state=random_state),
        "c04_decision_tree": DecisionTreeClassifier(random_state=random_state),
        "c05_random_forest": RandomForestClassifier(
            n_estimators=200, random_state=random_state, n_jobs=-1
        ),
        "c06_naive_bayes": BernoulliNB(),
        "c07_gradient_boosting": GradientBoostingClassifier(random_state=random_state),
        "k01_kmeans": KMeans(n_clusters=3, n_init=10, random_state=random_state),
        "k02_dbscan": DBSCAN(eps=0.5, min_samples=5),
        "k03_hierarchical": AgglomerativeClustering(n_clusters=2),
        "d01_pca": PCA(n_components=2, random_state=random_state),
        "d02_tsne": TSNE(
            n_components=2, perplexity=30, init="pca", learning_rate="auto",
            random_state=random_state,
        ),
    }
    if project_id in estimators:
        return estimators[project_id]
    if project_id == "d03_umap":
        try:
            import umap
        except ImportError as exc:  # pragma: no cover - depends on optional env
            raise ImportError(
                "UMAP project requires umap-learn: python -m pip install umap-learn"
            ) from exc
        return umap.UMAP(
            n_components=2, n_neighbors=15, min_dist=0.1, random_state=random_state
        )
    raise KeyError(f"No estimator registered for project_id={project_id!r}")


def build_supervised_pipeline(project_id: str, X_train: Any) -> Pipeline:
    """Build ``preprocessor -> [polynomial] -> model`` without fitting anything."""
    steps: list[tuple[str, Any]] = [("preprocessor", make_preprocessor(X_train, project_id))]
    if project_id == "r02_polynomial_regression":
        steps.extend(
            [
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("poly_scaler", StandardScaler()),
            ]
        )
    steps.append(("model", get_estimator(project_id)))
    return Pipeline(steps)


def build_unsupervised_pipeline(project_id: str, features: Any) -> Pipeline:
    """Build an unsupervised preprocessing + embedding/clustering pipeline.

    Unlike supervised pipelines there is no target column and no stratification;
    the preprocessor is still fitted only on the data passed to ``fit``.
    """
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(features, project_id)),
            ("model", get_estimator(project_id)),
        ]
    )


def get_param_grid(project_id: str) -> dict[str, list[Any]]:
    """Return a small, educational hyperparameter grid for each project."""
    grids: dict[str, dict[str, list[Any]]] = {
        "r01_linear_regression": {"model__fit_intercept": [True, False]},
        "r02_polynomial_regression": {
            "poly__degree": [1, 2, 3],
            "model__fit_intercept": [True],
        },
        "r03_ridge_regression": {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
        "r04_lasso_regression": {"model__alpha": [0.001, 0.01, 0.1, 1.0]},
        "r05_elasticnet_regression": {
            "model__alpha": [0.01, 0.1, 1.0],
            "model__l1_ratio": [0.2, 0.5, 0.8],
        },
        "c01_logistic_regression": {
            "model__C": [0.01, 0.1, 1.0, 10.0],
            "model__solver": ["liblinear"],
        },
        "c02_knn": {
            "model__n_neighbors": [3, 5, 7, 11],
            "model__weights": ["uniform", "distance"],
        },
        "c03_svm": {
            "model__C": [0.1, 1.0, 10.0],
            "model__kernel": ["linear", "rbf"],
            "model__gamma": ["scale", 0.01],
        },
        "c04_decision_tree": {
            "model__max_depth": [None, 3, 5, 8],
            "model__min_samples_leaf": [1, 3, 5],
        },
        "c05_random_forest": {
            "model__n_estimators": [150, 300],
            "model__max_depth": [None, 12],
            "model__min_samples_leaf": [1, 3],
        },
        "c06_naive_bayes": {
            "model__alpha": [0.1, 0.5, 1.0],
            "model__fit_prior": [True, False],
        },
        "c07_gradient_boosting": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [2, 3],
        },
        "k01_kmeans": {"model__n_clusters": [2, 3, 4, 5]},
        "k02_dbscan": {
            "model__eps": [0.4, 0.6, 0.8, 1.0],
            "model__min_samples": [4, 6, 8],
        },
        "k03_hierarchical": {
            "model__n_clusters": [2, 3, 4],
            "model__linkage": ["ward", "complete", "average"],
        },
        "d01_pca": {"model__n_components": [2, 3, 5, 10]},
        "d02_tsne": {"model__perplexity": [5, 15, 30, 50]},
        "d03_umap": {
            "model__n_neighbors": [5, 15, 30],
            "model__min_dist": [0.0, 0.1, 0.5],
        },
    }
    return grids[project_id]


def scoring_for(category: str) -> str:
    """Return a scikit-learn scorer name appropriate for the problem type."""
    return {
        "regression": "neg_root_mean_squared_error",
        "classification": "f1_weighted",
    }[category]


def feature_importance(model: Any) -> tuple[str, Any] | None:
    """Return (kind, per-feature values) when the estimator exposes importance.

    Multiclass ``coef_`` matrices are reduced by mean absolute value across
    classes so that the result has one number per transformed feature.
    """
    if hasattr(model, "coef_"):
        coefficients = np.asarray(model.coef_)
        values = (
            np.mean(np.abs(coefficients), axis=0)
            if coefficients.ndim > 1
            else np.abs(coefficients).ravel()
        )
        return "mean_abs_coefficient", values
    if hasattr(model, "feature_importances_"):
        return "impurity_importance", np.asarray(model.feature_importances_).ravel()
    return None
