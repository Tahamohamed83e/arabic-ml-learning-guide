"""Reload the trained pipeline and recompute evaluation metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ml_playground import data, evaluation, preprocessing, training

PROJECT_ID = "r05_elasticnet_regression"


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
