"""Leakage-safe preprocessing for r02_polynomial_regression."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ml_playground import data, preprocessing


def build_splits():
    """Engineer deterministic features and save train/test CSVs."""
    frame = data.load_raw_dataset(PROJECT_ROOT)
    config = data.load_project_config(PROJECT_ROOT)
    split = preprocessing.prepare_split(frame, config["project_id"], config["category"])
    preprocessing.save_split(split, PROJECT_ROOT)
    return split


def main() -> None:
    split = build_splits()
    print("Train shape:", split["X_train"].shape)
    print("Test shape:", split["X_test"].shape)
    print("Stratified:", split["stratified"])
    print("Numeric:", split["numeric_features"])
    print("Categorical:", split["categorical_features"])
    print("Saved:", PROJECT_ROOT / "data" / "processed")


if __name__ == "__main__":
    main()
