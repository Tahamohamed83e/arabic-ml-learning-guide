"""Dataset acquisition, project discovery and raw-data helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn import datasets

from .registry import REPO_ROOT_NAME, get_spec

REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_root() -> Path:
    """Return the absolute repository root."""
    return REPO_ROOT


def find_project_root(start: Path | str | None = None) -> Path:
    """Find the algorithm-project directory containing ``project.json``.

    Notebooks are executed from their own directory, so walking upwards is
    more reliable than assuming a fixed working directory.
    """
    current = Path(start).resolve() if start is not None else Path.cwd().resolve()
    if current.is_file():
        current = current.parent
    for candidate in [current, *current.parents]:
        if (candidate / "project.json").is_file():
            return candidate
    raise FileNotFoundError(
        "Could not find project.json. Run this code inside an algorithm project "
        "or pass the project directory explicitly."
    )


def load_project_config(start: Path | str | None = None) -> dict[str, Any]:
    """Read ``project.json`` from the nearest project directory."""
    root = find_project_root(start)
    return json.loads((root / "project.json").read_text(encoding="utf-8"))


def project_paths(start: Path | str | None = None) -> dict[str, Path]:
    """Return common project paths as ``pathlib.Path`` objects."""
    root = find_project_root(start)
    return {
        "root": root,
        "raw": root / "data" / "raw",
        "processed": root / "data" / "processed",
        "models": root / "models",
        "figures": root / "reports" / "figures",
        "reports": root / "reports",
    }


def _openml_frame(spec: Any) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch an OpenML dataset and standardize its target column."""
    bunch = datasets.fetch_openml(
        name=spec.openml_name,
        version=spec.openml_version,
        as_frame=True,
        return_X_y=False,
    )
    frame = bunch.data.copy()
    target = bunch.target.copy()
    target.name = "target"
    frame["target"] = target
    if spec.project_id == "r05_elasticnet_regression":
        frame["target"] = pd.to_numeric(frame["target"], errors="raise").astype(float)
    # OpenML categorical columns survive better as plain strings in CSV round-trips.
    for column in frame.columns:
        if isinstance(frame[column].dtype, pd.CategoricalDtype):
            frame[column] = frame[column].astype("string")
    return frame, dict(bunch.details or {})


def _sklearn_frame(spec: Any) -> pd.DataFrame:
    """Fetch a scikit-learn dataset and standardize its target column."""
    loader = getattr(datasets, spec.loader)
    bunch = loader(as_frame=True)
    frame = bunch.data.copy()
    frame["target"] = bunch.target.copy()
    return frame


def download_dataset(project_id: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download one real dataset described by the registry.

    Returns the frame and a JSON-serialisable information dictionary. No
    synthetic fallback is used: failure is reported to the caller.
    """
    spec = get_spec(project_id)
    if spec.source_kind == "openml":
        frame, details = _openml_frame(spec)
        source_url = spec.public_url
    elif spec.source_kind == "sklearn":
        frame = _sklearn_frame(spec)
        source_url = spec.public_url
        details = {}
    else:  # pragma: no cover - registry validation should prevent this
        raise ValueError(f"Unknown source_kind: {spec.source_kind}")

    if spec.sample_rows is not None and len(frame) > spec.sample_rows:
        frame = frame.sample(n=spec.sample_rows, random_state=42).reset_index(drop=True)
    else:
        frame = frame.reset_index(drop=True)

    info = {
        "project_id": spec.project_id,
        "algorithm": spec.algorithm,
        "category": spec.category,
        "dataset_name": spec.display_name,
        "source_kind": spec.source_kind,
        "source_url": source_url,
        "target_description": spec.target_description,
        "why_appropriate": spec.why,
        "notes": spec.notes,
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
        "feature_columns": [c for c in frame.columns if c != "target"],
        "target_column": "target",
        "target_values_sample": [str(v) for v in frame["target"].head(5).tolist()],
        "retrieved_at_utc": pd.Timestamp.utcnow().isoformat(),
        "openml_details": details,
    }
    return frame, info


def load_raw_dataset(start: Path | str | None = None) -> pd.DataFrame:
    """Load ``data/raw/dataset.csv`` for the nearest project.

    Raises a clear error instead of silently creating fake data.
    """
    raw_dir = project_paths(start)["raw"]
    path = raw_dir / "dataset.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found: {path}. Run `python scripts/download_datasets.py` "
            "from the repository root first."
        )
    return pd.read_csv(path)


def save_raw_dataset(
    frame: pd.DataFrame, info: dict[str, Any], project_root: Path | str
) -> Path:
    """Write raw CSV and its source metadata into a project's data/raw folder."""
    root = Path(project_root)
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / "dataset.csv"
    frame.to_csv(csv_path, index=False)
    (raw_dir / "dataset_info.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return csv_path


def save_processed_split(
    train: pd.DataFrame,
    test: pd.DataFrame,
    project_root: Path | str,
    split_info: dict[str, Any] | None = None,
) -> None:
    """Persist the train/test split after cleaning and feature engineering."""
    processed_dir = Path(project_root) / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(processed_dir / "train.csv", index=False)
    test.to_csv(processed_dir / "test.csv", index=False)
    if split_info is not None:
        (processed_dir / "split_info.json").write_text(
            json.dumps(split_info, indent=2, ensure_ascii=False), encoding="utf-8"
        )


def load_processed_split(start: Path | str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load processed train/test frames."""
    processed_dir = project_paths(start)["processed"]
    train_path, test_path = processed_dir / "train.csv", processed_dir / "test.csv"
    if not train_path.is_file() or not test_path.is_file():
        raise FileNotFoundError(
            f"Processed split not found in {processed_dir}. Run 02_Data_Preprocessing "
            "notebook or `python src/preprocessing.py` first."
        )
    return pd.read_csv(train_path), pd.read_csv(test_path)


def describe_frame(frame: pd.DataFrame) -> dict[str, Any]:
    """Return a compact JSON-friendly description of a DataFrame."""
    return {
        "shape": list(frame.shape),
        "dtypes": {str(k): str(v) for k, v in frame.dtypes.items()},
        "missing_values": {str(k): int(v) for k, v in frame.isna().sum().items()},
        "duplicate_rows": int(frame.duplicated().sum()),
        "numerical_summary": json.loads(
            frame.select_dtypes(include=[np.number]).describe().to_json()
        ),
    }
