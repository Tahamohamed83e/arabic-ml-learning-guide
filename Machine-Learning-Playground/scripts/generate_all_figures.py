"""Generate EDA and model-diagnostic figures for every project.

This is useful after ``train_all.py`` (or a fresh clone) because the teaching
notebooks save figures interactively, while this script refreshes them in bulk.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ml_playground.registry import SPECS  # noqa: E402

CATEGORY_FOLDER = {
    "regression": "01_Regression",
    "classification": "02_Classification",
    "clustering": "03_Clustering",
    "dimensionality_reduction": "04_Dimensionality_Reduction",
}


def main() -> int:
    """Run each project's visualization module and record failures."""
    status: dict[str, dict] = {}
    failures = 0
    for spec in SPECS:
        project = REPO_ROOT / CATEGORY_FOLDER[spec.category] / spec.project_id
        started = time.time()
        result = subprocess.run(
            [sys.executable, str(project / "src" / "visualization.py")],
            cwd=project,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        figures = sorted((project / "reports" / "figures").glob("*.png"))
        if result.returncode == 0:
            status[spec.project_id] = {
                "status": "figures_generated",
                "figure_count": len(figures),
                "seconds": round(time.time() - started, 1),
            }
            print(f"[figures] {spec.project_id}: {len(figures)}", flush=True)
        else:
            failures += 1
            status[spec.project_id] = {
                "status": "failed",
                "error": (result.stderr or result.stdout)[-1000:],
            }
            print(f"  FAILED {spec.project_id}: {(result.stderr or result.stdout)[-300:]}", flush=True)
    (REPO_ROOT / "figure_status.json").write_text(
        json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nFigure generation succeeded for {len(SPECS) - failures}/{len(SPECS)} projects.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
