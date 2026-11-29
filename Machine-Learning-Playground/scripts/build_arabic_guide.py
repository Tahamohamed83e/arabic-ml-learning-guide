"""Build the Arabic ML learning guide from repository facts.

Usage::

    python scripts/build_arabic_guide.py

The generator reads the registry, each project's dataset metadata, metrics and
training summary, and the real figure files. It writes six notebooks and
``README_AR.md`` under ``06_Arabic_ML_Learning_Guide``. No measured result is
hard-coded here.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import nbformat as nbf  # noqa: E402
from ml_playground.notebook_factory import code, md, write_notebook  # noqa: E402
from ml_playground.registry import SPECS  # noqa: E402

from arabic_guide_facts import (  # noqa: E402
    CATEGORY_AR,
    GUIDE_DIR,
    REPO_ROOT as FACTS_ROOT,
    format_value,
    load_facts,
    project_root,
    rel_link,
)
from arabic_guide_sections import (  # noqa: E402
    BOOTSTRAP,
    algorithm_cells,
    comparison_table,
)
from arabic_content_classification import CLASSIFICATION_TEACHING  # noqa: E402
from arabic_content_regression import REGRESSION_TEACHING  # noqa: E402
from arabic_content_unsupervised import UNSUPERVISED_TEACHING  # noqa: E402

TEACHING = {**REGRESSION_TEACHING, **CLASSIFICATION_TEACHING, **UNSUPERVISED_TEACHING}

CATEGORY_ORDER = [
    ("regression", "01_Regression_AR.ipynb", "01_Regression"),
    ("classification", "02_Classification_AR.ipynb", "02_Classification"),
    ("clustering", "03_Clustering_AR.ipynb", "03_Clustering"),
    ("dimensionality_reduction", "04_Dimensionality_Reduction_AR.ipynb", "04_Dimensionality_Reduction"),
]

CATEGORY_INTRO = {
    "regression": (
        "الانحدار يتنبأ بقيمة عددية مستمرة. في هذا الدليل خمسة نماذج تبدأ بخط مستقيم وتنتهي بمزيج من عقوبتي L1 وL2. "
        "المقاييس المحفوظة هي MAE وMSE وRMSE وR2 وAdjusted_R2؛ و`GridSearchCV` يختار المعلمات بتقليل RMSE داخل التحقق المتبادل."
    ),
    "classification": (
        "التصنيف يتنبأ بفئة. سبعة نماذج هنا تمثل عائلات مختلفة: خطي، جار، هامش، شجرة، ensemble، بايز، وboosting. "
        "التقييم يعتمد على Accuracy وPrecision/Recall/F1 وROC-AUC وPR-AUC؛ وضبط المعلمات يستخدم `f1_weighted` مع تقسيم طبقي."
    ),
    "clustering": (
        "التجميع لا يستخدم التسميات أثناء التدريب. التسميات المتاحة في بيانات wine وseeds والأوراق النقدية تُستعمل فقط كدليل خارجي. "
        "اختيار المعلمات يدوي عبر شبكة معيارية لأن `GridSearchCV` لا يستطيع تسجيل نموذج بلا `score`؛ ومعيار الاختيار هو Silhouette."
    ),
    "dimensionality_reduction": (
        "تقليل الأبعاد يبحث عن تمثيل أخفض يحافظ على التباين أو على الجوار. PCA خطي وقابل لإعادة البناء التقريبي؛ "
        "t-SNE وUMAP غير خطيين ويهدفان للتصور. التسميات تُستخدم لتقييم الجوار فقط، لا في التدريب."
    ),
}


def toc(categories: list[str], section4: tuple[str, str]) -> str:
    lines = [
        "## جدول المحتويات / Table of contents",
        "",
        "1. [كيف تقرأ هذا الدليل](#1-كيف-تقرأ-هذا-الدليل)",
        "2. [الأهداف التعليمية](#2-الأهداف-التعليمية)",
        "3. [الخوارزميات](#3-الخوارزميات)",
    ]
    for index, category in enumerate(categories, start=1):
        lines.append(f"   - {CATEGORY_AR[category]}")
    lines.append(f"4. [{section4[0]}](#{section4[1]})")
    lines.extend([
        "5. [الملخص](#5-الملخص)",
        "6. [المراجع](#6-المراجع)",
    ])
    return "\n".join(lines)


def header_cells(categories: list[str], section4: tuple[str, str]) -> list:
    return [
        md(
            "# دليل تعلّم آلة التعلم — " + " / ".join(CATEGORY_AR[c] for c in categories) + "\n\n"
            "هذا الدليل العربي مكتوب من التنفيذ الفعلي للمستودع: ملفات البيانات، والمقاييس المحفوظة، وأفضل المعلمات، "
            "والأشكال الموجودة. المصطلحات التقنية تبقى بالإنجليزية لترتبط مباشرة بالكود.\n\n"
            "> **قاعدة الصدق / Truth policy:** كل رقم معروض هنا يأتي من ملفات `reports/` أو `data/raw/` داخل كل مشروع. "
            "لا توجد نتائج مُختلقة ولا وعود بأداء غير مقيس.\n\n"
            + toc(categories, section4)
        ),
        md(
            "## 1. كيف تقرأ هذا الدليل\n\n"
            "لكل خوارزمية عشرون نقطة تعليمية: التعريف، التشبيه، المشكلة، الخطوات، الرياضيات، الرموز، الافتراضات، "
            "ملاءمة البيانات، نوع الخصائص، نوع العلاقة، المزايا، القيود، المعلمات، متى تستخدمها، متى تتجنبها، "
            "التطبيقات، مجموعة البيانات الفعلية، التنفيذ في هذا المستودع، النتائج المقيسة، ثم خلية قابلة للتنفيذ. "
            "الخلية الأخيرة تقرأ الملفات بدل إعادة كتابة الأرقام، وتعرض الصور الموجودة فقط.\n\n"
            "للتشغيل من أي مكان داخل المستودع، ابدأ بالخلية الأولى (`BOOTSTRAP`) التي ترفع جذر المستودع إلى `sys.path`."
        ),
        md(
            "## 2. الأهداف التعليمية\n\n"
            "- أن تشرح كل خوارزمية بلسان عربي وتصل بين حدسها ومعادلتها.\n"
            "- أن تعرف ماذا يفعل كل سهم في المسار `Pipeline` ولماذا يمنع تسريب البيانات.\n"
            "- أن تقرأ `metrics.json` وتفسّر الأرقام في سياق البيانات لا مقارنة عشوائية عبر بيانات مختلفة.\n"
            "- أن تختار خوارزمية استناداً إلى نوع المشكلة وطبيعة البيانات وتكلفة الخطأ.\n"
            "- أن تُشغّل أمثلة صغيرة فعلية وتتحقق من الأشكال بدل افتراضها."
        ),
        code(BOOTSTRAP),
    ]


def summary_cells(facts_list: list[dict], extra: str = "") -> list:
    names = "، ".join(f["spec"].algorithm for f in facts_list)
    links = "\n".join(
        f"- [{f['spec'].project_id}]({f['readme']}) — {f['spec'].algorithm}: "
        f"`{f['headline']}` = `{format_value(f['headline_value'])}`"
        for f in facts_list
    )
    return [
        md(
            "## 5. الملخص\n\n"
            f"تعرّفت في هذا الدليل على: {names}.\n\n{links}\n\n" + extra
        ),
        md(
            "## 6. المراجع\n\n"
            "- [دليل الخوارزميات (00_ML_Algorithms_Guide)](../00_ML_Algorithms_Guide/README.md)\n"
            "- [سجل البيانات الموثق (DATASET_REGISTRY.md)](../DATASET_REGISTRY.md)\n"
            "- [مقارنة النماذج](../05_Model_Comparison/README.md)\n"
            "- [حالة المشروع](../PROJECT_STATUS.md)\n"
            "- توثيق scikit-learn الرسمي: <https://scikit-learn.org/stable/user_guide.html>\n"
            "- OpenML: <https://www.openml.org/>"
        ),
    ]


def build_category_notebook(category: str, filename: str, folder: str) -> Path:
    specs = [spec for spec in SPECS if spec.category == category]
    facts_list = [load_facts(spec) for spec in specs]
    cells = header_cells(
        [category],
        ("مقارنة سريعة داخل هذه الفئة", "4-مقارنة-سريعة-داخل-هذه-الفئة"),
    )
    cells.append(md(f"## 3. الخوارزميات\n\n{CATEGORY_INTRO[category]}"))
    for spec, facts in zip(specs, facts_list):
        cells.extend(algorithm_cells(spec, facts, TEACHING[spec.project_id]))

    cells.append(md(
        "## 4. مقارنة سريعة داخل هذه الفئة\n\n"
        "انتبه: هذه المقارنة تجمع مشاريع ذات **بيانات مختلفة**، لذلك هي مقارنة تعليمية للتعرف على النماذج، "
        "وليست حكماً علمياً بأن نموذجاً أفضل من آخر. المقارنة العادلة على بيانات واحدة موجودة في "
        "[05_Model_Comparison](../05_Model_Comparison/README.md).\n\n"
        + comparison_table(facts_list)
    ))
    cells.extend(summary_cells(facts_list))
    return write_notebook(GUIDE_DIR / filename, cells)


def _attribute_row(facts: dict) -> str:
    spec = facts["spec"]
    values = [
        f"`{spec.project_id}`",
        spec.algorithm,
        CATEGORY_AR[spec.category],
        facts["dataset_name"],
        facts["source_url"],
        format_value(facts["rows"]),
        format_value(facts["columns"]),
        format_value(facts["feature_count"]),
        f"`{facts['target_column']}`",
        facts["scaler"],
        f"`{facts['pipeline']}`",
        f"`{facts['scoring']}`",
        f"`{format_value(facts['best_params'])}`",
        f"`{format_value(facts['score'])}` ({facts['score_key']})",
        f"`{facts['headline']}` = `{format_value(facts['headline_value'])}`",
    ]
    return "| " + " | ".join(values) + " |"


ATTRIBUTE_NAMES = [
    "project_id", "algorithm", "category", "dataset", "source_url", "rows", "columns",
    "feature_count", "target_column", "scaler", "pipeline", "tuning_scoring",
    "best_params", "selection_score", "headline_metric",
]


def build_choice_notebook() -> Path:
    facts_list = [load_facts(spec) for spec in SPECS]
    cells = header_cells(
        ["regression", "classification", "clustering", "dimensionality_reduction"],
        ("جدول المقارنة والسيناريوهات", "4-جدول-المقارنة-والسيناريوهات"),
    )
    cells.append(md(
        "## 3. كيف تختار خوارزمية؟\n\n"
        "ابدأ من نوع السؤال: هل تتنبأ برقم (Regression)، أم بفئة (Classification)، "
        "أم تبحث عن بنية بدون تسميات (Clustering)، أم تريد تمثيلاً أخفض (Dimensionality Reduction)؟ "
        "ثم اسأل عن حجم البيانات، وتكلفة الخطأ، والحاجة للتفسير، وزمن التنبؤ. "
        "المقاييس وحدها لا تكفي: أعلى R2 أو F1 ليس بالضرورة أفضل قرار في السياق الحقيقي."
    ))
    header = "| " + " | ".join(ATTRIBUTE_NAMES) + " |\n" + "|" + "---|" * len(ATTRIBUTE_NAMES)
    cells.append(md(
        "## 4. جدول المقارنة والسيناريوهات\n\n"
        "### جدول بـ15 سمة لكل خوارزميات المشروع\n\n"
        + header + "\n" + "\n".join(_attribute_row(f) for f in facts_list) + "\n\n"
        "كل القيم في الجدول مأخوذة من ملفات المشروع؛ `selection_score` هو `best_cv_score` للمشرف و"
        "`best_selection_score` لغير المشرف."
    ))

    cells.append(code('''# إعادة بناء جدول الـ15 سمة من الملفات نفسها (لا قيم ثابتة في الخلية).
from pathlib import Path
import json
import pandas as pd

rows = []
for spec in _registry_specs:
    root = _repo_root / _category_folder[spec.category] / spec.project_id
    info = json.loads((root / "data" / "raw" / "dataset_info.json").read_text(encoding="utf-8"))
    all_metrics = json.loads((root / "reports" / "metrics.json").read_text(encoding="utf-8"))
    metrics = all_metrics.get("final_test") or all_metrics.get("final_unsupervised") or {}
    summary = json.loads((root / "reports" / "training_summary.json").read_text(encoding="utf-8"))
    key = "R2" if spec.category == "regression" else "F1_weighted" if spec.category == "classification" else "Silhouette" if spec.category == "clustering" else "Trustworthiness_10"
    score = summary.get("best_cv_score", summary.get("best_selection_score"))
    rows.append({
        "project_id": spec.project_id,
        "algorithm": spec.algorithm,
        "category": spec.category,
        "dataset": info["dataset_name"],
        "rows": info["rows"],
        "columns": info["columns"],
        "feature_count": len(info["feature_columns"]),
        "target": info["target_column"],
        "best_params": summary.get("best_params"),
        "selection_score": score,
        "headline": key,
        "headline_value": metrics.get(key),
    })
comparison_df = pd.DataFrame(rows)
print(comparison_df[["project_id", "algorithm", "headline", "headline_value"]].to_string(index=False))
'''))

    # Preparation cell must come before the executable table cell.
    cells.insert(len(cells) - 1, code('''# تحضير الكائنات التي تستخدمها الخلية التالية.
from ml_playground.registry import SPECS as _registry_specs

_category_folder = {
    "regression": "01_Regression",
    "classification": "02_Classification",
    "clustering": "03_Clustering",
    "dimensionality_reduction": "04_Dimensionality_Reduction",
}
'''))

    scenarios = [
        ("A", "توقّع مؤشر تطور مرض من 10 قياسات سريرية، وتريد خط أساس يشرح الاتجاه",
         "راجع `r01_linear_regression`: الانحدار الخطي مناسب لأن العلاقة تقريبية خطية وعدد الخصائص قليل؛ "
         "لكن R2 المقيس على الاختبار لا يخبرك بالسببية، والـ residuals يجب فحصها. "
         "إن ظهر انحناء واضح انتقل إلى `r02_polynomial_regression` مع تحقق صارم من الدرجة."),
        ("B", "توقّع سعر سيارة من مواصفات مترابطة كثيرة، مع عينات محدودة",
         "راجع `r03_ridge_regression`: عقوبة L2 تثبّت المعاملات عندما ترتبط الخصائص، وتحتفظ بكلها. "
         "إن أردت قائمة قصيرة بالخصائص فجرّب `r04_lasso_regression`، وإن أردت التوازن بين الاثنين فـ `r05_elasticnet_regression`."),
        ("C", "تشخيص ورم من 30 قياساً رقمياً، والخطأ في الفئة المفقودة مكلف",
         "راجع `c03_svm`: SVC مع RBF وC مضبوطين يعطي F1_weighted مرتفعاً ويوفر ROC-AUC وPR-AUC. "
         "لا تقارن رقمه مباشرة بنموذج على بيانات أخرى؛ قارن داخل نفس البيانات عبر "
         "[Classification_Comparison.ipynb](../05_Model_Comparison/Classification_Comparison.ipynb). "
         "افحص Recall_positive لأن تكلفة تفويت الورم أعلى من تكلفة الإنذار الخاطئ."),
        ("D", "تجميع عينات دون تسميات، مع توقّع وجود نقاط شاذة",
         "ابدأ بـ `k01_kmeans` إن توقّعت مجموعات مدمجة وعددها معروف؛ أما إن كان الشكل غير منتظم أو أردت تمام الضجيج "
         "فاستخدم `k02_dbscan`، ولاحظ عدد نقاط الضجيج المسجّل في مقاييسه. `k03_hierarchical` مناسب عندما تريد رؤية "
         "مستويات التشابه قبل اختيار العدد. التسميات هنا للتحقق الخارجي فقط."),
        ("E", "تصوير بيانات عالية الأبعاد أو ضغطها قبل نموذج لاحق",
         "إن أردت ضغطاً خطياً قابلاً لإعادة البناء وتفسير التباين، استخدم `d01_pca` وانظر إلى Explained_Variance_Ratio. "
         "إن أردت إبراز تجمعات محلية للعرض فقط فاستخدم `d02_tsne` أو `d03_umap`؛ لا تفسّر المسافات بين المجموعات "
         "كأنها وحدة قياس، ولا تستخدم الرسم كخصائص نهائية دون تحقق. قارن الجوار بـ Trustworthiness.")
    ]
    cells.append(md(
        "### سيناريوهات القرار (A–E)\n\n"
        + "\n\n".join(f"#### السيناريو {tag}: {title}\n\n{reason}" for tag, title, reason in scenarios)
        + "\n\n> تنبيه منهجي: الأرقام المقيسة في مشاريع مختلفة لا تُقارن ببعضها مباشرة لأن البيانات مختلفة. "
        "المقارنة العادلة تجري على بيانات واحدة ونفس التقسيم كما في `05_Model_Comparison`."
    ))

    extra = (
        "الخلاصة العملية: حدّد نوع المشكلة أولاً، ثم حجم البيانات والحاجة للتفسير، ثم اقرأ المقاييس في سياقها، "
        "ثم افحص تسريب البيانات والتقسيم قبل التدريب. "
        "الجدول أعلاه يعطيك حقائق كل مشروع، والسيناريوهات تعطيك طريقة التفكير لا حكماً مطلقاً."
    )
    cells.extend(summary_cells(facts_list, extra))
    return write_notebook(GUIDE_DIR / "05_How_To_Choose_An_Algorithm_AR.ipynb", cells)


def build_readme(facts_list: list[dict]) -> Path:
    links = [
        ("00_Project_Overview_AR.ipynb", "نظرة عامة على المستودع ومنهجيته"),
        ("01_Regression_AR.ipynb", "الانحدار: 5 خوارزميات"),
        ("02_Classification_AR.ipynb", "التصنيف: 7 خوارزميات"),
        ("03_Clustering_AR.ipynb", "التجميع: 3 خوارزميات"),
        ("04_Dimensionality_Reduction_AR.ipynb", "تقليل الأبعاد: 3 خوارزميات"),
        ("05_How_To_Choose_An_Algorithm_AR.ipynb", "كيف تختار الخوارزمية؟ جدول 15 سمة + سيناريوهات A–E"),
    ]
    lines = [
        "# الدليل العربي لتعلّم آلة التعلم / Arabic ML Learning Guide",
        "",
        "هذا الدليل شروح تعليمية عربية مستندة إلى **التنفيذ الفعلي** للمستودع، لا إلى أمثلة وهمية. "
        "كل خوارزمية تُشرح بعشرين نقطة، وتُنسب إلى مشروع حقيقي ببياناته ومقاييسه المحفوظة وأشكاله الموجودة.",
        "",
        "## الدفاتر / Notebooks",
        "",
    ]
    lines.extend(f"- [{name}]({name}) — {description}" for name, description in links)
    lines.extend([
        "",
        "## ما الذي تجده في كل دفتر؟",
        "",
        "- تعريف الخوارزمية وتشبيه عربي، ثم خطواتها والأساس الرياضي مع صيغ LaTeX.",
        "- شرح الرموز، الافتراضات، المزايا، القيود، وأهم المعلمات (Hyperparameters).",
        "- حقوق البيانات من `data/raw/dataset_info.json`: المصدر، الحجم، الخصائص، والهدف.",
        "- المسار الفعلي المستخدم: `ColumnTransformer` داخل `Pipeline`، وطريقة الضبط والتقسيم.",
        "- قيم مأخوذة حرفياً من `reports/metrics.json` و`reports/training_summary.json`.",
        "- خلايا قابلة للتنفيذ تقرأ هذه الملفات وتعرض الأشكال الموجودة فقط.",
        "",
        "## طريقة التشغيل",
        "",
        "```powershell",
        "python -m pip install -r requirements.txt",
        "python scripts/build_arabic_guide.py",
        "python scripts/verify_arabic_guide.py",
        "```",
        "",
        "افتح الدفاتر من داخل جذر المستودع؛ الخلية الأولى في كل دفتر تضيف جذر المستودع إلى `sys.path` "
        "حتى تعمل من أي دليل فرعي.",
        "",
        "## سياسة الصدق",
        "",
        "- لا توجد نتائج مختلقة: إذا كان ملف أو شكل غير موجود، يُقال ذلك صراحةً.",
        "- المقاييس عبر مشاريع مختلفة ليست قابلة للمقارنة المباشرة؛ راجع `05_Model_Comparison`.",
        "- المصطلحات التقنية تبقى بالإنجليزية لتطابق الكود والتوثيق الرسمي.",
        "",
        "## المراجع",
        "",
        "- [سجل البيانات](../DATASET_REGISTRY.md)",
        "- [دليل الخوارزميات](../00_ML_Algorithms_Guide/README.md)",
        "- [حالة المشروع](../PROJECT_STATUS.md)",
    ])
    path = GUIDE_DIR / "README_AR.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def build_overview_notebook() -> Path:
    facts_list = [load_facts(spec) for spec in SPECS]
    counts = {c: sum(1 for f in facts_list if f["spec"].category == c) for c in CATEGORY_AR}
    lines = [
        "| الفئة | عدد المشاريع | الدفتر |",
        "|---|---:|---|",
    ]
    for category, filename, _ in CATEGORY_ORDER:
        lines.append(
            f"| {CATEGORY_AR[category]} | {counts[category]} | [{filename}]({filename}) |"
        )
    cells = header_cells(
        list(CATEGORY_AR),
        ("كيف تتابع التعلم", "4-كيف-تابع-التعلم"),
    )
    cells.append(md(
        "## 3. نظرة عامة على المستودع\n\n"
        "المستودع يحتوي على 18 مشروعاً حقيقياً: 5 انحدار، 7 تصنيف، 3 تجميع، و3 تقليل أبعاد. "
        "كل مشروع يمر بدورة كاملة: فهم البيانات، استكشافها، المعالجة، بناء `Pipeline`، التدريب، "
        "التقييم، الضبط، ثم التفسير. بيئة العمل لا تحتوي على Kaggle API مُعدّ، لذلك استُخدمت بيانات "
        "OpenML وUCI mirrors ومجموعات scikit-learn المدمجة، وهذا موثّق في [سجل البيانات](../DATASET_REGISTRY.md).\n\n"
        "### خريطة الدليل\n\n" + "\n".join(lines) + "\n\n"
        "### قواعد التطبيق الموحّدة\n\n"
        "- **`Pipeline`**: المعالجة والتحويل والنموذج في كائن واحد، فتُعاد ملاءمة المعالجة داخل كل طية CV.\n"
        "- **`ColumnTransformer`**: مسار رقمي (وسيط + Scaler) ومسار فئوي (منوال + OneHotEncoder).\n"
        "- **التقسيم قبل الملاءمة**: 80/20 و`random_state=42`، و`stratify` في التصنيف.\n"
        "- **المشرف vs غير المشرف**: التصنيف والانحدار يستخدمان `GridSearchCV`؛ التجميع وتقليل الأبعاد "
        "يستخدمان بحثاً يدوياً لأن لا توجد تسميات للتسجيل داخل التدريب.\n"
        "- **الاختبار يُلمس مرة واحدة بعد اختيار المعلمات.**"
    ))
    cells.append(code('''# جرد حقيقي لملفات المستودع: لا تُعرض أرقام إلا إن وُجدت ملفاتها.
from pathlib import Path
import json
from ml_playground.registry import SPECS

root = _repo_root
status = {}
for spec in SPECS:
    project = root / ("01_Regression" if spec.category == "regression" else
                      "02_Classification" if spec.category == "classification" else
                      "03_Clustering" if spec.category == "clustering" else
                      "04_Dimensionality_Reduction") / spec.project_id
    metrics_path = project / "reports" / "metrics.json"
    status[spec.project_id] = {
        "dataset_info": (project / "data" / "raw" / "dataset_info.json").is_file(),
        "metrics": metrics_path.is_file(),
        "figures": len(list((project / "reports" / "figures").glob("*.png"))) if (project / "reports" / "figures").is_dir() else 0,
    }
print("projects:", len(status))
print("with metrics:", sum(1 for v in status.values() if v["metrics"]))
print("with figures:", sum(1 for v in status.values() if v["figures"] > 0))
'''))
    cells.append(md(
        "## 4. كيف تتابع التعلم؟\n\n"
        "ابدأ بدفاتر الفئة التي تهمك، ثم اقرأ دفتر «كيف تختار خوارزمية؟» لترى جدول المقارنة والسيناريوهات. "
        "وللمقارنة العادلة على بيانات واحدة راجع [05_Model_Comparison](../05_Model_Comparison/README.md)."
    ))
    cells.extend(summary_cells(facts_list))
    return write_notebook(GUIDE_DIR / "00_Project_Overview_AR.ipynb", cells)


def main() -> None:
    assert FACTS_ROOT == REPO_ROOT
    if not GUIDE_DIR.is_dir():
        GUIDE_DIR.mkdir(parents=True)
    built: list[Path] = []
    built.append(build_overview_notebook())
    for category, filename, _ in CATEGORY_ORDER:
        built.append(build_category_notebook(category, filename, ""))
    built.append(build_choice_notebook())
    facts_list = [load_facts(spec) for spec in SPECS]
    built.append(build_readme(facts_list))
    for path in built:
        if path.suffix == ".ipynb":
            nbf.validate(nbf.read(path, as_version=4))
        print("written", path.relative_to(REPO_ROOT).as_posix())


if __name__ == "__main__":
    main()
