"""Download every registered real dataset into its project's data/raw folder.

Kaggle is intentionally not used: the API is not installed/configured here.
All sources are openly accessible OpenML or scikit-learn datasets.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from build_dataset_registry import build_registry  # noqa: E402
from ml_playground.data import download_dataset, save_raw_dataset  # noqa: E402
from ml_playground.registry import SPECS  # noqa: E402

CATEGORY_FOLDER = {
    "regression": "01_Regression",
    "classification": "02_Classification",
    "clustering": "03_Clustering",
    "dimensionality_reduction": "04_Dimensionality_Reduction",
}


def project_directory(project_id: str, category: str) -> Path:
    """Map a registry id to its algorithm project directory."""
    return REPO_ROOT / CATEGORY_FOLDER[category] / project_id


def main() -> int:
    """Download all datasets and write a repository-level manifest."""
    manifest: dict[str, dict] = {}
    failures: list[str] = []
    for spec in SPECS:
        print(f"[download] {spec.project_id}: {spec.display_name}")
        try:
            frame, info = download_dataset(spec.project_id)
            project_dir = project_directory(spec.project_id, spec.category)
            save_raw_dataset(frame, info, project_dir)
            manifest[spec.project_id] = {
                "status": "downloaded",
                "rows": info["rows"],
                "source_url": info["source_url"],
                "raw_path": str((project_dir / "data" / "raw" / "dataset.csv").relative_to(REPO_ROOT)),
            }
        except Exception as exc:  # keep going; report honestly at the end
            failures.append(f"{spec.project_id}: {type(exc).__name__}: {exc}")
            manifest[spec.project_id] = {"status": "failed", "error": str(exc)}
            print(f"  FAILED: {type(exc).__name__}: {exc}")
    (REPO_ROOT / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    # Document the acquired datasets in the same acquisition step.
    try:
        registry_path = build_registry(REPO_ROOT)
        print("Dataset registry:", registry_path)
    except Exception as exc:  # never hide a documentation failure
        failures.append(f"DATASET_REGISTRY.md: {type(exc).__name__}: {exc}")
        print(f"  REGISTRY FAILED: {type(exc).__name__}: {exc}")
    print(f"\nDownloaded: {sum(v['status'] == 'downloaded' for v in manifest.values())}/{len(SPECS)}")
    if failures:
        print("Failures:")
        for failure in failures:
            print(" -", failure)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
