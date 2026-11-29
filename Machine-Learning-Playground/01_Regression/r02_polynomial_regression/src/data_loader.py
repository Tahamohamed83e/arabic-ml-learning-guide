"""Dataset loader for r02_polynomial_regression."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parents[1]
sys.path.insert(0, str(REPO_ROOT))

from ml_playground import data, registry


def load_data() -> "pd.DataFrame":
    """Return the raw DataFrame from ``data/raw/dataset.csv``."""
    return data.load_raw_dataset(PROJECT_ROOT)


def main() -> None:
    """Print dataset information; optionally re-download the real source."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Re-fetch from the documented source")
    args = parser.parse_args()
    if args.download:
        spec = registry.get_spec("r02_polynomial_regression")
        frame, info = data.download_dataset(spec.project_id)
        data.save_raw_dataset(frame, info, PROJECT_ROOT)
    frame = load_data()
    info_path = PROJECT_ROOT / "data" / "raw" / "dataset_info.json"
    if info_path.is_file():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        print("Source:", info["source_url"])
        print("Target:", info["target_description"])
    print("Shape:", frame.shape)
    print("Columns:", list(frame.columns))
    print("Missing values:", int(frame.isna().sum().sum()))
    print("Target summary:")
    print(frame["target"].describe(include="all").to_string())


if __name__ == "__main__":
    main()
