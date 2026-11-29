"""Generate the project's EDA and model-diagnostic figures."""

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
