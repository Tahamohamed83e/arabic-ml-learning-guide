"""Execute a representative (or full) set of notebooks and record results.

Executed copies are written to ``execution_reports/`` so the original teaching
notebooks remain clean.
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

REPO_ROOT = Path(__file__).resolve().parents[1]

SAMPLE = [
    "01_Regression/r01_linear_regression/notebooks/01_Data_Understanding_and_EDA.ipynb",
    "01_Regression/r01_linear_regression/notebooks/02_Data_Preprocessing_and_Feature_Engineering.ipynb",
    "01_Regression/r01_linear_regression/notebooks/03_Model_Training_and_Evaluation.ipynb",
    "01_Regression/r01_linear_regression/notebooks/04_Model_Interpretation.ipynb",
    "02_Classification/c01_logistic_regression/notebooks/01_Data_Understanding_and_EDA.ipynb",
    "02_Classification/c01_logistic_regression/notebooks/02_Data_Preprocessing_and_Feature_Engineering.ipynb",
    "02_Classification/c01_logistic_regression/notebooks/03_Model_Training_and_Evaluation.ipynb",
    "02_Classification/c01_logistic_regression/notebooks/04_Model_Interpretation.ipynb",
    "02_Classification/c04_decision_tree/notebooks/04_Model_Interpretation.ipynb",
    "03_Clustering/k01_kmeans/notebooks/01_Data_Understanding_and_EDA.ipynb",
    "03_Clustering/k01_kmeans/notebooks/02_Data_Preprocessing_and_Feature_Engineering.ipynb",
    "03_Clustering/k01_kmeans/notebooks/03_Model_Training_and_Evaluation.ipynb",
    "03_Clustering/k01_kmeans/notebooks/04_Model_Interpretation.ipynb",
    "04_Dimensionality_Reduction/d01_pca/notebooks/01_Data_Understanding_and_EDA.ipynb",
    "04_Dimensionality_Reduction/d01_pca/notebooks/02_Data_Preprocessing_and_Feature_Engineering.ipynb",
    "04_Dimensionality_Reduction/d01_pca/notebooks/03_Model_Training_and_Evaluation.ipynb",
    "04_Dimensionality_Reduction/d01_pca/notebooks/04_Model_Interpretation.ipynb",
    "05_Model_Comparison/Regression_Comparison.ipynb",
    "05_Model_Comparison/Classification_Comparison.ipynb",
    "05_Model_Comparison/Clustering_Comparison.ipynb",
]


def main() -> int:
    """Execute notebooks and save a JSON status report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Execute every notebook (slow)")
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Execute only notebooks whose relative path contains one of these strings",
    )
    parser.add_argument("--timeout", type=int, default=1800)
    args = parser.parse_args()

    if args.all:
        paths = sorted(REPO_ROOT.glob("0[1-4]_*/*/notebooks/*.ipynb")) + sorted(
            REPO_ROOT.glob("05_Model_Comparison/*.ipynb")
        )
    else:
        paths = [REPO_ROOT / relative for relative in SAMPLE]
    if args.only:
        paths = [
            path for path in paths
            if any(token in str(path.relative_to(REPO_ROOT)) for token in args.only)
        ]
        if not paths:
            raise SystemExit("No notebooks matched --only filters.")

    output_dir = REPO_ROOT / "execution_reports"
    output_dir.mkdir(parents=True, exist_ok=True)
    status_path = REPO_ROOT / "notebook_execution_status.json"
    status: dict[str, dict] = {}
    if status_path.is_file():
        status.update(json.loads(status_path.read_text(encoding="utf-8")))
    for path in paths:
        relative = str(path.relative_to(REPO_ROOT))
        print(f"[execute] {relative}", flush=True)
        try:
            notebook = nbformat.read(path, as_version=4)
            resources = {"metadata": {"path": str(path.parent)}}
            processor = ExecutePreprocessor(
                timeout=args.timeout, kernel_name="python3", allow_errors=False
            )
            executed, _ = processor.preprocess(notebook, resources)
            safe_name = relative.replace("/", "__").replace("\\", "__")
            out_path = output_dir / safe_name.replace(".ipynb", ".executed.ipynb")
            nbformat.write(executed, out_path)
            status[relative] = {"status": "executed", "output": str(out_path.relative_to(REPO_ROOT))}
        except Exception as exc:
            status[relative] = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-2000:],
            }
            print("  FAILED:", status[relative]["error"][:400], flush=True)
    status_path.write_text(
        json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    batch_ok = sum(status[str(p.relative_to(REPO_ROOT))]["status"] == "executed" for p in paths)
    total_ok = sum(v["status"] == "executed" for v in status.values())
    print(f"\nBatch executed: {batch_ok}/{len(paths)}; recorded total: {total_ok}/{len(status)}")
    return 0 if batch_ok == len(paths) else 1


if __name__ == "__main__":
    raise SystemExit(main())
