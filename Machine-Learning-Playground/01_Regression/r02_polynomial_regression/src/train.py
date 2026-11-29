"""Train and tune the Polynomial Regression pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ml_playground import data, evaluation, models, preprocessing, training, visualization

PROJECT_ID = "r02_polynomial_regression"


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
