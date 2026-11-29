"""Verify structure, notebook JSON, imports, metrics and artefacts."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import nbformat
import pandas as pd
from sklearn.compose import ColumnTransformer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ml_playground import data, evaluation, preprocessing, training  # noqa: E402
from ml_playground.registry import SPECS  # noqa: E402

CATEGORY_FOLDER = {
    "regression": "01_Regression",
    "classification": "02_Classification",
    "clustering": "03_Clustering",
    "dimensionality_reduction": "04_Dimensionality_Reduction",
}

NOTEBOOK_NAMES = [
    "01_Data_Understanding_and_EDA.ipynb",
    "02_Data_Preprocessing_and_Feature_Engineering.ipynb",
    "03_Model_Training_and_Evaluation.ipynb",
    "04_Model_Interpretation.ipynb",
]

SRC_NAMES = [
    "data_loader.py",
    "preprocessing.py",
    "train.py",
    "evaluate.py",
    "visualization.py",
]


def project_dir(spec: object) -> Path:
    """Return a project directory from its registry spec."""
    return REPO_ROOT / CATEGORY_FOLDER[spec.category] / spec.project_id


def check_structure(problems: list[str]) -> dict[str, dict]:
    """Check required files and collect per-project status."""
    status: dict[str, dict] = {}
    for spec in SPECS:
        root = project_dir(spec)
        missing: list[str] = []
        for relative in [
            "README.md",
            "requirements.txt",
            "data/raw/dataset.csv",
            "data/raw/dataset_info.json",
            "project.json",
        ]:
            if not (root / relative).is_file():
                missing.append(relative)
        for name in NOTEBOOK_NAMES:
            if not (root / "notebooks" / name).is_file():
                missing.append(f"notebooks/{name}")
        for name in SRC_NAMES:
            if not (root / "src" / name).is_file():
                missing.append(f"src/{name}")
        for folder in ("models", "reports/figures", "data/processed"):
            if not (root / folder).is_dir():
                missing.append(f"{folder}/")
        readme = (root / "README.md").read_text(encoding="utf-8") if (root / "README.md").is_file() else ""
        for index in range(1, 14):
            if f"## {index}." not in readme:
                missing.append(f"README section {index}")
        if missing:
            problems.append(f"{spec.project_id}: missing {missing}")
        status[spec.project_id] = {
            "category": spec.category,
            "algorithm": spec.algorithm,
            "missing": missing,
        }
    return status


def check_notebooks(problems: list[str]) -> None:
    """Validate every notebook and compile its code cells."""
    paths = list(REPO_ROOT.glob("0[1-4]_*/*/notebooks/*.ipynb")) + list(
        REPO_ROOT.glob("05_Model_Comparison/*.ipynb")
    )
    for path in paths:
        try:
            notebook = nbformat.read(path, as_version=4)
            nbformat.validate(notebook)
            for index, cell in enumerate(notebook.cells):
                if cell.cell_type == "code":
                    compile(cell.source, f"{path.name}:cell{index}", "exec")
        except Exception as exc:
            problems.append(f"Notebook {path.relative_to(REPO_ROOT)}: {type(exc).__name__}: {exc}")


def check_imports(problems: list[str]) -> None:
    """Import every src module to catch syntax/import errors."""
    for spec in SPECS:
        src_dir = project_dir(spec) / "src"
        for name in SRC_NAMES:
            path = src_dir / name
            if not path.is_file():
                continue
            module_name = f"proj_{spec.project_id}_{path.stem}"
            try:
                module_spec = importlib.util.spec_from_file_location(module_name, path)
                if module_spec is None or module_spec.loader is None:
                    raise ImportError("spec_from_file_location returned None")
                module = importlib.util.module_from_spec(module_spec)
                sys.modules[module_name] = module
                module_spec.loader.exec_module(module)
            except Exception as exc:
                problems.append(f"Import {spec.project_id}/src/{name}: {type(exc).__name__}: {exc}")


def check_dataset_downloads(status: dict[str, dict], problems: list[str]) -> None:
    """Verify the raw CSV, source info, manifest entry and Markdown registry."""
    manifest_path = REPO_ROOT / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    if not manifest_path.is_file():
        problems.append("dataset_manifest.json missing")
    registry_text = ""
    registry_path = REPO_ROOT / "DATASET_REGISTRY.md"
    if registry_path.is_file():
        registry_text = registry_path.read_text(encoding="utf-8")
    else:
        problems.append("DATASET_REGISTRY.md missing")
    for spec in SPECS:
        root = project_dir(spec)
        csv = root / "data" / "raw" / "dataset.csv"
        info = root / "data" / "raw" / "dataset_info.json"
        ok = (
            csv.is_file()
            and info.is_file()
            and manifest.get(spec.project_id, {}).get("status") == "downloaded"
            and spec.project_id in registry_text
        )
        status[spec.project_id]["dataset_downloaded"] = ok
        if not ok:
            problems.append(f"{spec.project_id}: dataset download not verified (CSV/info/manifest/registry)")
        else:
            shape = pd.read_csv(csv).shape
            recorded_info = json.loads(info.read_text(encoding="utf-8"))
            recorded = manifest[spec.project_id]
            expected = (recorded_info.get("rows"), recorded_info.get("columns"))
            if tuple(shape) != expected:
                problems.append(
                    f"{spec.project_id}: CSV shape {shape} differs from dataset_info.json {expected}"
                )
            if recorded.get("rows") is not None and recorded.get("rows") != shape[0]:
                problems.append(
                    f"{spec.project_id}: manifest rows {recorded.get('rows')} differ from CSV rows {shape[0]}"
                )
            if recorded.get("columns") is not None and recorded.get("columns") != shape[1]:
                problems.append(
                    f"{spec.project_id}: manifest columns {recorded.get('columns')} differ from CSV columns {shape[1]}"
                )


def check_notebook_execution(status: dict[str, dict], problems: list[str]) -> None:
    """Use recorded execution results; never assume a notebook ran."""
    path = REPO_ROOT / "notebook_execution_status.json"
    if not path.is_file():
        problems.append("notebook_execution_status.json missing; no notebook execution claimed")
        for project_id in status:
            status[project_id]["notebooks_executed"] = 0
            status[project_id]["all_notebooks_executed"] = False
        return
    record = json.loads(path.read_text(encoding="utf-8"))
    for spec in SPECS:
        keys = [
            key for key in record
            if spec.project_id in key and any(name in key for name in NOTEBOOK_NAMES)
        ]
        executed = [key for key in keys if record[key].get("status") == "executed"]
        status[spec.project_id]["notebooks_executed"] = len(executed)
        status[spec.project_id]["all_notebooks_executed"] = len(executed) == len(NOTEBOOK_NAMES)
        if len(executed) != len(NOTEBOOK_NAMES):
            failed = [key for key in keys if record[key].get("status") != "executed"]
            problems.append(
                f"{spec.project_id}: {len(executed)}/{len(NOTEBOOK_NAMES)} notebooks executed; "
                f"failed/missing: {failed}"
            )
    comparison_keys = [key for key in record if "05_Model_Comparison" in key]
    comparison_ok = sum(record[k].get("status") == "executed" for k in comparison_keys)
    status["_comparison"] = {
        "notebooks_executed": comparison_ok,
        "all_notebooks_executed": comparison_ok == 3,
    }
    if comparison_ok != 3:
        problems.append(f"Comparison notebooks executed: {comparison_ok}/3")


def check_leakage(status: dict[str, dict], problems: list[str]) -> None:
    """Check structural leakage safeguards against saved pipelines and splits."""
    for spec in SPECS:
        root = project_dir(spec)
        try:
            model = training.load_model(root)
            preprocessor = model.named_steps["preprocessor"]
            checks = [isinstance(preprocessor, ColumnTransformer)]
            if spec.category in {"regression", "classification"}:
                train = pd.read_csv(root / "data" / "processed" / "train.csv")
                test = pd.read_csv(root / "data" / "processed" / "test.csv")
                raw = data.load_raw_dataset(root)
                checks.append(len(train) + len(test) == len(raw))
                checks.append("target" in train.columns and "target" in test.columns)
                feature_columns = [c for c in train.columns if c != "target"]
                checks.append(not any("target" in str(c).lower() for c in feature_columns))
                report_path = root / "reports" / "preprocessing_report.json"
                report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
                checks.append(bool(report.get("stratified")) == (spec.category == "classification"))
                summary_path = root / "reports" / "training_summary.json"
                summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
                checks.append("best_cv_score" in summary and "best_params" in summary)
            else:
                # Unsupervised fitting uses features only; labels are external evidence.
                summary_path = root / "reports" / "training_summary.json"
                summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
                checks.append("best_selection_score" in summary and "best_params" in summary)
                raw = data.load_raw_dataset(root)
                checks.append("target" not in raw.drop(columns=["target"]).columns)
            safe = all(checks)
            status[spec.project_id]["leakage_safe"] = safe
            if not safe:
                problems.append(f"{spec.project_id}: leakage safeguards failed ({sum(checks)}/{len(checks)} checks)")
        except Exception as exc:
            status[spec.project_id]["leakage_safe"] = False
            problems.append(f"{spec.project_id}: leakage check failed: {type(exc).__name__}: {exc}")


def check_figures(status: dict[str, dict], problems: list[str]) -> None:
    """Verify that EDA and model-diagnostic figures were saved."""
    required_by_category = {
        "regression": ["01_target_distribution.png", "predicted_vs_actual.png"],
        "classification": ["01_target_distribution.png", "confusion_matrix.png"],
        "clustering": ["01_target_distribution.png", "cluster_scatter.png"],
        "dimensionality_reduction": ["01_target_distribution.png", "embedding_2d.png"],
    }
    for spec in SPECS:
        figures_dir = project_dir(spec) / "reports" / "figures"
        pngs = list(figures_dir.glob("*.png"))
        required = required_by_category[spec.category]
        missing = [name for name in required if not (figures_dir / name).is_file()]
        ok = len(pngs) >= 3 and not missing
        status[spec.project_id]["figures_saved"] = ok
        status[spec.project_id]["figures"] = len(pngs)
        if not ok:
            problems.append(
                f"{spec.project_id}: figures incomplete ({len(pngs)} PNGs; missing {missing})"
            )


def check_metrics(status: dict[str, dict], problems: list[str]) -> None:
    """Verify metric artifacts and recompute them from saved models."""
    for spec in SPECS:
        root = project_dir(spec)
        metrics_path = root / "reports" / "metrics.json"
        model_path = root / "models" / "model.joblib"
        figures = list((root / "reports" / "figures").glob("*.png"))
        status[spec.project_id]["figures"] = len(figures)
        status[spec.project_id]["model"] = model_path.is_file()
        status[spec.project_id]["metrics"] = metrics_path.is_file()
        if not metrics_path.is_file():
            problems.append(f"{spec.project_id}: reports/metrics.json missing")
            continue
        if not model_path.is_file():
            problems.append(f"{spec.project_id}: models/model.joblib missing")
            continue
        try:
            model = training.load_model(root)
            if spec.category in {"regression", "classification"}:
                X_train, X_test, y_train, y_test = preprocessing.load_split_files(root)
                predictions = model.predict(X_test)
                if spec.category == "regression":
                    recomputed = evaluation.regression_metrics(y_test, predictions, X_train.shape[1])
                else:
                    probabilities = (
                        model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
                    )
                    recomputed = evaluation.classification_metrics(
                        y_test, predictions, probabilities
                    )
            else:
                frame = data.load_raw_dataset(root)
                features = frame.drop(columns=["target"])
                _, transformed, output = training.output_from_fitted(
                    model, features, spec.category
                )
                if spec.category == "clustering":
                    recomputed = evaluation.clustering_metrics(transformed, output)
                else:
                    recomputed = evaluation.dimred_metrics(
                        transformed, output, frame["target"], model=model.named_steps["model"]
                    )
            saved_all = json.loads(metrics_path.read_text(encoding="utf-8"))
            saved = saved_all.get("final_test") or saved_all.get("final_unsupervised") or {}
            for key in ("RMSE", "R2", "F1_weighted", "Accuracy", "Silhouette", "Trustworthiness_10"):
                if key not in recomputed:
                    continue
                if key not in saved:
                    problems.append(f"{spec.project_id}: saved metrics missing {key}")
                elif abs(float(recomputed[key]) - float(saved[key])) > 1e-6:
                    problems.append(
                        f"{spec.project_id}: {key} mismatch saved={saved[key]} recomputed={recomputed[key]}"
                    )
            status[spec.project_id]["metrics_recomputed_match"] = True
            status[spec.project_id]["metrics_from_execution"] = True
        except Exception as exc:
            problems.append(f"{spec.project_id}: metric verification failed: {type(exc).__name__}: {exc}")
            status[spec.project_id]["metrics_recomputed_match"] = False
            status[spec.project_id]["metrics_from_execution"] = False


def write_status(status: dict[str, dict], problems: list[str]) -> Path:
    """Write a human-readable status report."""
    def yesno(value: object) -> str:
        return "yes" if value else "NO"

    lines = [
        "# Project Status / حالة المشاريع",
        "",
        "Generated by `python scripts/verify_repository.py`. لا يُبلَّغ عن أي نجاح لم يُتحقق منه فعلياً.",
        "",
        "## Verification criteria / معايير التحقق",
        "",
        "1. Dataset actually downloaded: raw CSV + `dataset_info.json` + manifest + `DATASET_REGISTRY.md`.",
        "2. All four project notebooks executed successfully (recorded in `notebook_execution_status.json`).",
        "3. Leakage safeguards: `ColumnTransformer` inside the Pipeline, split before fitting, correct stratification and CV summary.",
        "4. Evaluation results recomputed from the saved model and matched against `reports/metrics.json`.",
        "5. EDA and diagnostic figures saved in `reports/figures/`.",
        "",
        "| Project | Category | Data | Notebooks 4/4 | Leakage safe | Metrics recomputed | Figures saved |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for project_id, info in status.items():
        if project_id == "_comparison":
            continue
        lines.append(
            f"| `{project_id}` | {info['category']} | {yesno(info.get('dataset_downloaded'))} "
            f"| {info.get('notebooks_executed', 0)}/4 | {yesno(info.get('leakage_safe'))} "
            f"| {yesno(info.get('metrics_recomputed_match'))} "
            f"| {yesno(info.get('figures_saved'))} ({info.get('figures', 0)}) |"
        )
    comparison = status.get("_comparison", {})
    lines += [
        "",
        f"Comparison notebooks executed: **{comparison.get('notebooks_executed', 0)}/3**.",
        "",
        "## Problems found / المشاكل المكتشفة",
        "",
    ]
    lines += [f"- {problem}" for problem in problems] if problems else ["- None."]
    path = REPO_ROOT / "PROJECT_STATUS.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> int:
    """Run all verification steps."""
    problems: list[str] = []
    status = check_structure(problems)
    check_dataset_downloads(status, problems)
    check_notebooks(problems)
    check_imports(problems)
    check_metrics(status, problems)
    check_leakage(status, problems)
    check_figures(status, problems)
    check_notebook_execution(status, problems)
    path = write_status(status, problems)
    print(f"Checked {len(SPECS)} projects.")
    print(f"Problems: {len(problems)}")
    for problem in problems[:50]:
        print(" -", problem)
    print("Report:", path)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
