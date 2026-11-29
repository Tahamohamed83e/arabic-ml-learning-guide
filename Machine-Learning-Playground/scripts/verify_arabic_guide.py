"""Validate and execute the Arabic guide notebooks.

Checks performed:
- notebook JSON validity and compilable code cells;
- execution of every code cell in a fresh kernel;
- resolution of relative Markdown links;
- 20-point coverage for all 18 algorithms;
- the 15-attribute comparison table and scenarios A-E;
- absence of stray non-Arabic/non-Latin scripts in generated Markdown.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ml_playground.registry import SPECS  # noqa: E402

GUIDE_DIR = REPO_ROOT / "06_Arabic_ML_Learning_Guide"
NOTEBOOKS = [
    "00_Project_Overview_AR.ipynb",
    "01_Regression_AR.ipynb",
    "02_Classification_AR.ipynb",
    "03_Clustering_AR.ipynb",
    "04_Dimensionality_Reduction_AR.ipynb",
    "05_How_To_Choose_An_Algorithm_AR.ipynb",
]


def allowed_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x20 <= code <= 0x7E
        or 0x00A0 <= code <= 0x00FF  # Latin-1 punctuation and symbols
        or code in (0x09, 0x0A, 0x0D)
        or 0x0600 <= code <= 0x06FF
        or 0x0750 <= code <= 0x077F
        or 0x08A0 <= code <= 0x08FF
        or 0x2000 <= code <= 0x206F
        or 0x0370 <= code <= 0x03FF  # Greek symbols
        or 0x1D00 <= code <= 0x1D7F  # phonetic superscripts
        or 0x2070 <= code <= 0x209F  # superscripts/subscripts
        or 0x2190 <= code <= 0x21FF  # arrows
        or 0x2C00 <= code <= 0x2C7F  # Latin extended additions
        or 0x2200 <= code <= 0x22FF  # math operators
        or 0xFB50 <= code <= 0xFDFF
        or 0xFE70 <= code <= 0xFEFF
    )


def check_links(markdown: str, source: Path, problems: list[str]) -> None:
    for target in re.findall(r"\]\(([^)]+)\)", markdown):
        if target.startswith(("http://", "https://", "#")):
            continue
        clean = target.split("#", 1)[0]
        if not clean:
            continue
        resolved = (GUIDE_DIR / clean).resolve()
        if not resolved.exists():
            problems.append(f"{source.name}: broken link {target}")


def main() -> int:
    problems: list[str] = []
    if not GUIDE_DIR.is_dir():
        print("Missing guide directory:", GUIDE_DIR)
        return 1

    for name in NOTEBOOKS:
        path = GUIDE_DIR / name
        if not path.is_file():
            problems.append(f"missing notebook {name}")
            continue
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        markdown = "\n".join(
            cell.source for cell in notebook.cells if cell.cell_type == "markdown"
        )
        for number, cell in enumerate(notebook.cells, 1):
            if cell.cell_type == "code":
                try:
                    compile(cell.source, f"{name}:cell{number}", "exec")
                except SyntaxError as exc:
                    problems.append(f"{name}:cell{number}: {exc}")
        check_links(markdown, path, problems)
        for line_number, line in enumerate(markdown.splitlines(), 1):
            bad = sorted({ch for ch in line if not allowed_char(ch)})
            if bad:
                problems.append(
                    f"{name}:md line {line_number}: unexpected characters {''.join(bad)}"
                )

        processor = ExecutePreprocessor(timeout=600, kernel_name="python3", allow_errors=False)
        resources = {"metadata": {"path": str(GUIDE_DIR)}}
        try:
            processor.preprocess(notebook, resources)
            print(f"executed {name}: {len(notebook.cells)} cells")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{name}: execution failed: {type(exc).__name__}: {exc}")

    # Algorithm coverage: 20 numbered sections for each of the 18 projects.
    category_markdown = "\n".join(
        cell.source
        for name in NOTEBOOKS[1:5]
        for cell in nbformat.read(GUIDE_DIR / name, as_version=4).cells
        if cell.cell_type == "markdown"
    )
    blocks = re.split(r"(?=^## .+? \(`[a-z]\d+_)", category_markdown, flags=re.MULTILINE)
    for spec in SPECS:
        marker = f"## {spec.algorithm} (`{spec.project_id}`)"
        text = next((block for block in blocks if marker in block), "")
        if not text:
            problems.append(f"missing algorithm section for {spec.project_id}")
            continue
        missing = [n for n in range(1, 21) if f"### {n}. " not in text]
        if missing:
            problems.append(f"{spec.project_id}: missing section numbers {missing}")

    choice_path = GUIDE_DIR / NOTEBOOKS[-1]
    choice_md = "\n".join(
        cell.source
        for cell in nbformat.read(choice_path, as_version=4).cells
        if cell.cell_type == "markdown"
    )
    if "project_id | algorithm | category | dataset | source_url | rows | columns |" not in choice_md:
        problems.append("choice notebook: 15-attribute table header missing")
    for tag in "ABCDE":
        if f"#### السيناريو {tag}:" not in choice_md:
            problems.append(f"choice notebook: scenario {tag} missing")

    readme = GUIDE_DIR / "README_AR.md"
    if not readme.is_file():
        problems.append("missing README_AR.md")
    else:
        readme_text = readme.read_text(encoding="utf-8")
        for name in NOTEBOOKS:
            if f"[{name}]({name})" not in readme_text:
                problems.append(f"README_AR.md: missing link to {name}")

    if problems:
        print(f"Problems: {len(problems)}")
        for problem in problems[:60]:
            print("-", problem)
        return 1
    print(f"Arabic guide OK: {len(NOTEBOOKS)} notebooks executed, 18 algorithms covered.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
