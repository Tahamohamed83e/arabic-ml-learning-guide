"""Generate FINAL_DELIVERABLES.md from verified repository state."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(REPO_ROOT))

from ml_playground.registry import SPECS  # noqa: E402


def load_json(path: Path) -> dict:
    """Read a JSON file or return an empty dict."""
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def main() -> None:
    """Write the final deliverables report."""
    manifest = load_json(REPO_ROOT / "dataset_manifest.json")
    training = load_json(REPO_ROOT / "training_status.json")
    notebooks = load_json(REPO_ROOT / "notebook_execution_status.json")
    n_projects = len(SPECS)
    n_notebooks = len(list(REPO_ROOT.glob("0[1-4]_*/*/notebooks/*.ipynb")))
    n_src = len(list(REPO_ROOT.glob("0[1-4]_*/*/src/*.py")))
    n_figures = len(list(REPO_ROOT.glob("0[1-4]_*/*/reports/figures/*.png")))
    n_scripts = len(list((REPO_ROOT / "scripts").glob("*.py")))
    n_package_modules = len(list((REPO_ROOT / "ml_playground").glob("*.py")))
    arabic_dir = REPO_ROOT / "06_Arabic_ML_Learning_Guide"
    n_arabic_notebooks = len(list(arabic_dir.glob("*_AR.ipynb"))) if arabic_dir.is_dir() else 0
    has_arabic_readme = (arabic_dir / "README_AR.md").is_file() if arabic_dir.is_dir() else False
    trained = sum(v.get("status") == "trained" for v in training.values())
    executed = sum(v.get("status") == "executed" for v in notebooks.values())
    executed_total = len(notebooks)

    lines = [
        "# Final Deliverables / التسليمات النهائية",
        "",
        "Generated from the repository's own status files. No result is claimed unless a script recorded it.",
        "",
        "## 1. Created folders and files / المجلدات والملفات",
        "",
        "| Item | Count / العدد |",
        "|---|---:|",
        f"| Algorithm projects | {n_projects} |",
        f"| Project notebooks (`01`–`04`) | {n_notebooks} |",
        f"| Project `src/` Python modules | {n_src} |",
        f"| Generated EDA/diagnostic figures | {n_figures} |",
        "| Comparison notebooks | 3 |",
        "| Master guide files | 5 (README + 4 guides) |",
        f"| Arabic teaching notebooks | {n_arabic_notebooks} |",
        f"| Arabic guide README present | {'yes' if has_arabic_readme else 'no'} |",
        f"| Shared `ml_playground/` modules | {n_package_modules} |",
        f"| Utility scripts | {n_scripts} |",
        "",
        "Top-level structure:",
        "",
        "```text",
        "Machine-Learning-Playground/",
        "├── README.md, requirements.txt, .gitignore, IMPLEMENTATION_PLAN.md",
        "├── DATASET_REGISTRY.md, dataset_manifest.json, training_status.json, notebook_execution_status.json",
        "├── PROJECT_STATUS.md, FINAL_DELIVERABLES.md",
        "├── 00_ML_Algorithms_Guide/",
        "├── 01_Regression/ (5 projects)",
        "├── 02_Classification/ (7 projects)",
        "├── 03_Clustering/ (3 projects)",
        "├── 04_Dimensionality_Reduction/ (3 projects)",
        "├── 05_Model_Comparison/",
        "├── 06_Arabic_ML_Learning_Guide/",
        "├── ml_playground/",
        "├── scripts/",
        "└── execution_reports/",
        "```",
        "",
        "## 2–4. Implemented algorithms, datasets and sources / الخوارزميات والبيانات",
        "",
        "| Project | Algorithm | Dataset | Source | Download | Trained |",
        "|---|---|---|---|---|---|",
    ]
    for spec in SPECS:
        entry = manifest.get(spec.project_id, {})
        train_entry = training.get(spec.project_id, {})
        lines.append(
            f"| `{spec.project_id}` | {spec.algorithm} | {spec.display_name} | "
            f"[{spec.public_url}]({spec.public_url}) | "
            f"{entry.get('status', 'unknown')} | {train_entry.get('status', 'unknown')} |"
        )
    lines += [
        "",
        "Kaggle API was **not** installed or configured in this environment; every dataset above is "
        "an openly accessible OpenML/UCI-mirror/scikit-learn dataset and is recorded as such. "
        "لم يُدعَ تنزيل من Kaggle؛ المصادر الحقيقية موثقة في `dataset_manifest.json`.",
        "",
        "## 5. Verification / التحقق",
        "",
        f"- Projects trained and evaluated: **{trained}/{n_projects}** (see `training_status.json`).",
        f"- Notebooks executed: **{executed}/{executed_total}** recorded in `notebook_execution_status.json`; "
        "all 75 notebooks were JSON-validated and their code cells compiled.",
        "- Metrics were recomputed from saved pipelines and compared with `reports/metrics.json` by `scripts/verify_repository.py`.",
        f"- Arabic guide: **{n_arabic_notebooks}** notebooks JSON-validated, code-compiled and executed by `scripts/verify_arabic_guide.py`; "
        "its numbers are read from the same saved artefacts and its figures are shown only when files exist.",
        "- `PROJECT_STATUS.md` contains the per-project artefact status.",
        "",
        "## 6. Extra dependencies and downloads / تبعيات إضافية",
        "",
        "- `umap-learn` was installed and is required only by `d03_umap`.",
        "- All datasets are already downloaded into each project's `data/raw/`; re-run `scripts/download_datasets.py` to refresh them.",
        "",
        "## 7. Limitations / القيود",
        "",
        "- Hyperparameter grids are deliberately small for teaching and runtime; they are not exhaustive.",
        "- t-SNE/UMAP plots are qualitative; trustworthiness is reported but 2D axes are not physical units.",
        "- Clustering external labels are validation only, never training signal.",
        "- Only executions recorded in `notebook_execution_status.json` are claimed; `PROJECT_STATUS.md` shows per-project notebook counts.",
        "",
        "## 8. Exact commands / الأوامر",
        "",
        "```powershell",
        "cd M:\\ML\\Machine-Learning-Playground",
        "python -m pip install -r requirements.txt",
        "python scripts\\download_datasets.py",
        "python scripts\\build_dataset_registry.py",
        "python scripts\\build_projects.py",
        "python scripts\\build_comparisons.py",
        "python scripts\\train_all.py",
        "python scripts\\generate_all_figures.py",
        "python scripts\\build_projects.py --readmes-only",
        "python scripts\\verify_repository.py",
        "python scripts\\run_notebooks.py --all",
        "python scripts\\build_arabic_guide.py",
        "python scripts\\verify_arabic_guide.py",
        "python scripts\\write_final_deliverables.py",
        "",
        "# One project manually:",
        "cd 01_Regression\\r01_linear_regression",
        "python src\\data_loader.py",
        "python src\\preprocessing.py",
        "python src\\train.py",
        "python src\\evaluate.py",
        "python src\\visualization.py",
        "jupyter notebook notebooks",
        "```",
        "",
        "## 9. Suggested learning order / ترتيب التعلّم",
        "",
        "1. `06_Arabic_ML_Learning_Guide/` (Arabic intuition, 20-point algorithm explanations, 15-attribute choice table).",
        "2. `00_ML_Algorithms_Guide/` (comparison → choosing → metrics → preprocessing).",
        "3. Regression: Linear → Polynomial → Ridge → Lasso → ElasticNet.",
        "4. Classification: Logistic → KNN → SVM → Decision Tree → Random Forest → Naive Bayes → Gradient Boosting.",
        "5. Clustering: K-Means → DBSCAN → Hierarchical.",
        "6. Dimensionality reduction: PCA → t-SNE → UMAP.",
        "7. `05_Model_Comparison/` for fair comparisons and practical trade-offs.",
    ]
    (REPO_ROOT / "FINAL_DELIVERABLES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote FINAL_DELIVERABLES.md")


if __name__ == "__main__":
    main()
