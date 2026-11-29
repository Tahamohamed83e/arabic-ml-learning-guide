"""Run preprocessing + training for all 18 projects and record status."""

from __future__ import annotations

import argparse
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
    """Execute each project's preprocessing and training modules."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    status: dict[str, dict] = {}
    for spec in SPECS:
        project = REPO_ROOT / CATEGORY_FOLDER[spec.category] / spec.project_id
        if args.skip_existing and (project / "reports" / "metrics.json").is_file():
            status[spec.project_id] = {"status": "skipped_existing"}
            print(f"[skip] {spec.project_id}")
            continue
        started = time.time()
        print(f"[train] {spec.project_id}", flush=True)
        try:
            for script in ("preprocessing.py", "train.py", "evaluate.py", "visualization.py"):
                result = subprocess.run(
                    [sys.executable, str(project / "src" / script)],
                    cwd=project,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                if result.returncode != 0:
                    raise RuntimeError(f"{script} failed:\n{result.stdout[-2000:]}\n{result.stderr[-2000:]}")
            status[spec.project_id] = {
                "status": "trained",
                "seconds": round(time.time() - started, 1),
                "metrics_path": str((project / "reports" / "metrics.json").relative_to(REPO_ROOT)),
            }
        except Exception as exc:  # report every failure honestly
            status[spec.project_id] = {"status": "failed", "error": str(exc)[:1000]}
            print(f"  FAILED: {str(exc)[:400]}", flush=True)
    (REPO_ROOT / "training_status.json").write_text(
        json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    trained = sum(v["status"] == "trained" for v in status.values())
    print(f"\nTrained: {trained}/{len(SPECS)}")
    return 0 if trained == len(SPECS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
