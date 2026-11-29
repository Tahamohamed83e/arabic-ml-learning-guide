"""Create DATASET_REGISTRY.md from downloaded files and measured profiles.

This documents each real dataset used by the playground. Nothing is inferred
from memory: names, IDs, URLs and shapes come from ``dataset_info.json``, and
quality notes come from the actual saved CSV via ``eda.profile_dataset``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ml_playground import eda  # noqa: E402
from ml_playground.registry import SPECS  # noqa: E402

CATEGORY_FOLDER = {
    "regression": "01_Regression",
    "classification": "02_Classification",
    "clustering": "03_Clustering",
    "dimensionality_reduction": "04_Dimensionality_Reduction",
}

PROBLEM_LABEL = {
    "regression": "Supervised regression",
    "classification": "Supervised classification",
    "clustering": "Unsupervised clustering",
    "dimensionality_reduction": "Unsupervised dimensionality reduction",
}


def project_directory(project_id: str, category: str, repo_root: Path) -> Path:
    """Return the project directory for a registry entry."""
    return repo_root / CATEGORY_FOLDER[category] / project_id


def _dataset_id(info: dict, spec: object) -> str:
    """Return the verified OpenML/scikit-learn identifier."""
    details = info.get("openml_details") or {}
    if details.get("id"):
        version = details.get("version", "?")
        return f"OpenML `{details['id']}` (version `{version}`)"
    if spec.source_kind == "sklearn":
        return f"scikit-learn loader `{spec.loader}` (no OpenML/Kaggle numeric ID)"
    return "Not recorded in dataset_info.json"


def _original_url(info: dict) -> str:
    """Prefer the original source URL recorded by OpenML metadata."""
    details = info.get("openml_details") or {}
    return details.get("original_data_url") or info.get("source_url", "")


def _quality_issues(profile: dict, spec: object) -> str:
    """Build an honest quality note from measured profile values."""
    missing = {k: int(v) for k, v in profile.get("missing_values", {}).items() if v}
    duplicates = int(profile.get("duplicate_rows", 0))
    outliers = {k: int(v) for k, v in profile.get("outlier_counts_iqr", {}).items() if v}
    parts = []
    if missing:
        parts.append(f"Missing values: `{missing}`.")
    else:
        parts.append("No missing values detected.")
    if duplicates:
        parts.append(f"Duplicate rows: `{duplicates}`.")
    else:
        parts.append("No duplicate rows detected.")
    if outliers:
        preview = ", ".join(f"`{k}`={v}" for k, v in list(outliers.items())[:8])
        parts.append(f"IQR-flagged columns ({len(outliers)}): {preview}.")
    else:
        parts.append("No IQR-flagged numeric columns.")
    parts.append("IQR flags are candidates for inspection, not confirmed errors.")
    if spec.notes:
        parts.append(f"Source note: {spec.notes}")
    return " ".join(parts)


def build_registry(repo_root: Path = REPO_ROOT) -> Path:
    """Write the complete bilingual dataset registry Markdown file."""
    entries: list[dict] = []
    for spec in SPECS:
        project_dir = project_directory(spec.project_id, spec.category, repo_root)
        info_path = project_dir / "data" / "raw" / "dataset_info.json"
        csv_path = project_dir / "data" / "raw" / "dataset.csv"
        if not info_path.is_file() or not csv_path.is_file():
            raise FileNotFoundError(f"Missing raw dataset files for {spec.project_id}")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        import pandas as pd

        frame = pd.read_csv(csv_path)
        profile = eda.profile_dataset(frame)
        entries.append(
            {
                "project_id": spec.project_id,
                "algorithm": spec.algorithm,
                "dataset_name": info.get("dataset_name", spec.display_name),
                "original_url": _original_url(info),
                "download_url": info.get("source_url", spec.public_url),
                "dataset_id": _dataset_id(info, spec),
                "rows": int(info.get("rows", frame.shape[0])),
                "columns": int(info.get("columns", frame.shape[1])),
                "actual_shape": list(frame.shape),
                "target": info.get("target_description", spec.target_description),
                "target_column": info.get("target_column", "target"),
                "problem_type": PROBLEM_LABEL[spec.category],
                "why": info.get("why_appropriate", spec.why),
                "quality": _quality_issues(profile, spec),
                "raw_path": str(csv_path.relative_to(repo_root)).replace("\\", "/"),
            }
        )

    lines = [
        "# Dataset Registry / سجل البيانات",
        "",
        "Every dataset below is a **real, openly accessible dataset** downloaded into its project's "
        "`data/raw/dataset.csv`. Kaggle was not used because its API is not installed or configured here. "
        "كل بيانات حقيقية ومصدرها موثق؛ لم يتم استخدام Kaggle أو توليد بيانات صناعية.",
        "",
        "Generated by `python scripts/build_dataset_registry.py` from `dataset_info.json` and the saved CSVs. "
        "Rows/columns in the summary are the values recorded at download time; `Actual shape` is measured from the CSV now.",
        "",
        "## Summary / الملخص",
        "",
        "| Project | Dataset | ID | Rows × Columns | Target | Problem type |",
        "|---|---|---|---|---|---|",
    ]
    for entry in entries:
        lines.append(
            f"| `{entry['project_id']}` | {entry['dataset_name']} | {entry['dataset_id']} | "
            f"{entry['rows']} × {entry['columns']} | {entry['target_column']} | {entry['problem_type']} |"
        )

    lines += ["", "## Dataset details / تفاصيل كل البيانات", ""]
    for index, entry in enumerate(entries, start=1):
        lines += [
            f"### {index}. {entry['dataset_name']} — `{entry['project_id']}`",
            "",
            f"- **Dataset name / اسم البيانات:** {entry['dataset_name']}",
            f"- **Original source URL / المصدر الأصلي:** <{entry['original_url']}>",
            f"- **Download URL / رابط التنزيل:** <{entry['download_url']}>",
            f"- **Dataset ID:** {entry['dataset_id']}",
            f"- **Rows / الصفوف:** {entry['rows']} · **Columns / الأعمدة:** {entry['columns']} "
            f"(actual CSV: {entry['actual_shape'][0]} × {entry['actual_shape'][1]})",
            f"- **Target variable / المتغير الهدف:** `{entry['target_column']}` — {entry['target']}",
            f"- **Problem type / نوع المشكلة:** {entry['problem_type']} (algorithm: {entry['algorithm']})",
            f"- **Why suitable / لماذا تناسب الخوارزمية:** {entry['why']}",
            f"- **Known data quality issues / مشاكل جودة معروفة:** {entry['quality']}",
            f"- **Saved file / الملف المحفوظ:** `{entry['raw_path']}`",
            "",
        ]

    path = repo_root / "DATASET_REGISTRY.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    """Write the registry and print its location."""
    path = build_registry()
    print("Wrote", path)


if __name__ == "__main__":
    main()
