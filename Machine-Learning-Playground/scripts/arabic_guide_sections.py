"""Markdown/code cell builders for the Arabic learning guide."""

from __future__ import annotations

from typing import Any

from ml_playground.notebook_factory import code, md

from arabic_guide_facts import CATEGORY_AR, REPO_ROOT, format_value

BOOTSTRAP = '''from pathlib import Path
import json
import sys

_here = Path.cwd().resolve()
_repo_root = next(
    (p for p in [_here, *_here.parents] if (p / "ml_playground" / "__init__.py").is_file()),
    None,
)
if _repo_root is None:
    raise RuntimeError("Run this notebook from inside the Machine-Learning-Playground repository.")
sys.path.insert(0, str(_repo_root))
print("repo root:", _repo_root)
'''

SECTION_TITLES = [
    "التعريف والفكرة الأساسية",
    "تشبيه يقرّب المعنى",
    "المشكلة التي تحلّها",
    "خطوات العمل",
    "الأساس الرياضي",
    "شرح الرموز",
    "الافتراضات وما الذي تفترضه فعلياً",
    "متى تناسب بياناتك",
    "أنواع الخصائص المناسبة",
    "نوع العلاقة التي تمثّلها",
    "المزايا",
    "القيود والعيوب",
    "أهم المعلمات (Hyperparameters)",
    "متى تستخدمها",
    "متى تتجنّبها",
    "تطبيقات واقعية",
    "مجموعة البيانات في هذا المشروع",
    "التنفيذ داخل هذا المستودع",
    "النتائج الفعلية المقيسة",
    "كيف تجرّبها بنفسك والملفات المرتبطة",
]

TEACHING_KEYS = [
    "explanation",
    "analogy",
    "problem",
    "steps",
    "math",
    "symbols",
    "assumptions",
    "data_fit",
    "feature_types",
    "relationship",
    "advantages",
    "disadvantages",
    "hyperparameters",
    "when_use",
    "when_avoid",
    "applications",
]


def _facts_cell(facts: dict[str, Any]) -> str:
    """A runnable cell that prints the real artefacts of one project."""
    spec = facts["spec"]
    root_rel = facts["root"].relative_to(REPO_ROOT).as_posix()
    return f'''# اقرأ الحقائق من ملفات المشروع نفسها — لا تُكتب الأرقام هنا يدوياً.
project_id = "{spec.project_id}"
root = _repo_root / "{root_rel}"
info = json.loads((root / "data" / "raw" / "dataset_info.json").read_text(encoding="utf-8"))
all_metrics = json.loads((root / "reports" / "metrics.json").read_text(encoding="utf-8"))
metrics = all_metrics.get("final_test") or all_metrics.get("final_unsupervised") or {{}}
summary = json.loads((root / "reports" / "training_summary.json").read_text(encoding="utf-8"))

print("project:", project_id)
print("dataset:", info["dataset_name"], "| shape:", info["rows"], "x", info["columns"])
print("features:", len(info["feature_columns"]), "| target:", info["target_column"])
print("headline metric ({facts['headline']}):", metrics.get("{facts['headline']}"))
print("best params:", summary.get("best_params"))
print("figures:", sorted(p.name for p in (root / "reports" / "figures").glob("*.png")))
'''


def _figure_cell(facts: dict[str, Any]) -> str:
    """Display only figures that actually exist on disk."""
    spec = facts["spec"]
    root_rel = facts["root"].relative_to(REPO_ROOT).as_posix()
    return f'''# عرض الأشكال الموجودة فعلياً فقط؛ لا تُنشأ صور وهمية.
from IPython.display import Image, display

figure_dir = _repo_root / "{root_rel}" / "reports" / "figures"
images = sorted(figure_dir.glob("*.png"))
if images:
    for image_path in images:
        print(image_path.name)
        display(Image(filename=str(image_path), width=720))
else:
    print("لا توجد صور محفوظة لهذا المشروع.")
'''


def algorithm_cells(spec: Any, facts: dict[str, Any], teaching: dict[str, str]) -> list[Any]:
    """Build the 20-point educational block plus safe executable cells."""
    cells: list[Any] = []
    cells.append(md(f"## {spec.algorithm} (`{spec.project_id}`)\n\n"
                    f"**الفئة:** {CATEGORY_AR[spec.category]}  \n"
                    f"**المشروع:** [{spec.project_id}]({facts['readme']})"))

    for index, (title, key) in enumerate(zip(SECTION_TITLES, TEACHING_KEYS), start=1):
        cells.append(md(f"### {index}. {title}\n\n{teaching[key]}"))

    # Point 17 — dataset (from saved metadata)
    cells.append(md(
        f"### 17. {SECTION_TITLES[16]}\n\n"
        f"- **اسم البيانات:** {facts['dataset_name']}  \n"
        f"- **المصدر:** <{facts['source_url']}>  \n"
        f"- **معرف OpenML (إن وُجد):** {format_value(facts['openml_id'])}  \n"
        f"- **الحجم:** {format_value(facts['rows'])} صفاً × {format_value(facts['columns'])} عموداً؛ "
        f"عدد الخصائص {facts['feature_count']}  \n"
        f"- **العمود الهدف:** `{facts['target_column']}` — {facts['target_description']}  \n"
        f"- **لماذا هذه البيانات مناسبة؟** {facts['why']}  \n"
        f"- **ملاحظات المصدر:** {facts['notes'] or 'لا توجد ملاحظات إضافية في ملف البيانات.'}  \n"
        f"- **الملف:** [{facts['dataset_info']}]({facts['dataset_info']})"
    ))

    # Point 18 — implementation (from architecture, not invented)
    cells.append(md(
        f"### 18. {SECTION_TITLES[17]}\n\n"
        f"- **المسار الكامل:** `{facts['pipeline']}`  \n"
        f"- **المعالجة الرقمية:** تعويض بالوسيط (SimpleImputer) ثم "
        f"`{facts['scaler']}` داخل `ColumnTransformer`.  \n"
        f"- **المعالجة الفئوية:** تعويض بالمنوال ثم `OneHotEncoder(handle_unknown='ignore')`.  \n"
        f"- **فصل البيانات:** "
        + ("تقسيم 80/20 مع `random_state=42` و`stratify` للتصنيف؛ "
           if spec.category == "classification" else
           "تقسيم 80/20 مع `random_state=42` للانحدار؛ "
           if spec.category == "regression" else
           "لا يوجد تقسيم تدريب/اختبار؛ تُستخدم كل الصفوف، والتسميات للتحقق الخارجي فقط؛ ")
        + "التحويلات تُركَّب داخل Pipeline وتُعاد ملاءمتها في كل طية CV، فلا تتسرب معلومات الاختبار.  \n"
        f"- **ضبط المعلمات:** {facts['scoring']}  \n"
        f"- **الملفات:** [{facts['summary_file']}]({facts['summary_file']}) · "
        f"[{facts['metrics_file']}]({facts['metrics_file']})"
    ))

    # Point 19 — measured results
    metric_text = "\n".join(
        f"- `{key}`: `{format_value(value)}`" for key, value in facts["metrics"].items()
    ) or "- لا توجد مقاييس محفوظة."
    cells.append(md(
        f"### 19. {SECTION_TITLES[18]}\n\n"
        f"القيم التالية مأخوذة حرفياً من `reports/metrics.json` "
        f"(مفتاح التشغيل `final_test` أو `final_unsupervised`)، "
        f"وأفضل المعلمات من `reports/training_summary.json`:\n\n"
        f"**أفضل المعلمات:** `{format_value(facts['best_params'])}`  \n"
        f"**نتيجة الاختيار** (`{facts['score_key']}`): `{format_value(facts['score'])}`\n\n"
        f"**المقاييس المحفوظة:**\n\n{metric_text}\n\n"
        + ("**الأشكال المتاحة:** " + " · ".join(
            f"[{name}]({link})" for name, link in zip(
                [p.name for p in facts['figures']], facts['figure_links']
            )) if facts["figures"] else
           "**الأشكال:** لا توجد صور محفوظة لهذا المشروع حالياً.")
    ))

    # Point 20 — executable practice + links
    cells.append(md(
        f"### 20. {SECTION_TITLES[19]}\n\n"
        f"الخلية التالية تقرأ ملفات المشروع وتطبع الحقائق نفسها؛ "
        f"لا تحتاج إلى إعادة تدريب ولا تخترع أرقاماً. "
        f"ثم خلية تعرض الأشكال الموجودة فقط.\n\n"
        f"- [README المشروع]({facts['readme']})  \n"
        f"- [بيانات المشروع]({facts['dataset_info']})  \n"
        f"- [دليل الخوارزميات الإنجليزي](../00_ML_Algorithms_Guide/README.md)  \n"
        f"- [مقارنة النماذج](../05_Model_Comparison/README.md)"
    ))
    cells.append(code(_facts_cell(facts)))
    cells.append(code(_figure_cell(facts)))
    return cells


def comparison_table(facts_list: list[dict[str, Any]]) -> str:
    header = ("| المشروع | الخوارزمية | البيانات | الشكل | الخصائص | مقياس العنوان | القيمة | أفضل معلمات |\n"
              "|---|---|---|---:|---:|---|---|---|")
    rows = []
    for facts in facts_list:
        rows.append(
            f"| `{facts['spec'].project_id}` | {facts['spec'].algorithm} | {facts['dataset_name']} | "
            f"{facts['rows']}×{facts['columns']} | {facts['feature_count']} | "
            f"`{facts['headline']}` | `{format_value(facts['headline_value'])}` | "
            f"`{format_value(facts['best_params'])}` |"
        )
    return "\n".join([header, *rows])
