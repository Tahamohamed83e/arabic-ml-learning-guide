"""Generate validated Jupyter notebooks for every project."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

BOOTSTRAP = '''from pathlib import Path
import sys

_here = Path.cwd().resolve()
_repo_root = next(
    (p for p in [_here, *_here.parents] if (p / "ml_playground" / "__init__.py").is_file()),
    None,
)
if _repo_root is None:
    raise RuntimeError("Run this notebook from inside the Machine-Learning-Playground repository.")
sys.path.insert(0, str(_repo_root))
'''


def md(text: str) -> nbf.NotebookNode:
    """Create a Markdown cell."""
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str) -> nbf.NotebookNode:
    """Create a Python code cell."""
    return nbf.v4.new_code_cell(text.strip())


def write_notebook(path: Path | str, cells: list[nbf.NotebookNode]) -> Path:
    """Validate and write a notebook."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    }
    nbf.validate(notebook)
    nbf.write(notebook, path)
    return path


def _pair(knowledge: dict | None, key: str) -> tuple[str, str]:
    """Return the (English, Arabic) text for one knowledge-base key."""
    if not knowledge or key not in knowledge:
        return "", ""
    value = knowledge[key]
    if isinstance(value, (tuple, list)):
        english = str(value[0]) if len(value) > 0 else ""
        arabic = str(value[1]) if len(value) > 1 else ""
        return english, arabic
    return str(value), ""


def _educational_cell(
    spec: object, knowledge: dict | None, key: str, heading_en: str, heading_ar: str
) -> nbf.NotebookNode:
    """Create a project-specific explanation instead of repeated boilerplate."""
    english, arabic = _pair(knowledge, key)
    dataset_note = spec.notes or "See data/raw/dataset_info.json for source-specific notes."
    return md(
        f"## {heading_en} / {heading_ar} — {spec.algorithm}\n\n"
        f"**EN:** {english}\n\n**AR:** {arabic}\n\n"
        f"**Dataset link:** {spec.display_name}. {dataset_note}"
    )


def _header(spec: object, number: int, title: str, arabic_title: str) -> list[nbf.NotebookNode]:
    return [
        md(
            f"# {number:02d} — {title}\n\n"
            f"## {arabic_title}\n\n"
            f"**Project:** `{spec.project_id}` · **Algorithm:** {spec.algorithm} · "
            f"**Dataset:** {spec.display_name}\n\n"
            f"Source: {spec.public_url}\n\n"
            f"Technical terms stay in English; Arabic comments explain the reasoning."
        )
    ]


def notebook_01(spec: object, knowledge: dict | None = None) -> list[nbf.NotebookNode]:
    """Data Understanding and EDA notebook cells."""
    cells = _header(spec, 1, "Data Understanding and EDA", "فهم البيانات والتحليل الاستكشافي")
    cells.append(
        _educational_cell(
            spec, knowledge, "assumptions",
            "Assumption to verify in EDA", "الافتراض الذي نتحقق منه في الاستكشاف",
        )
    )
    cells += [
        md(
            "## Goals / الأهداف\n"
            "- Verify shape, dtypes, missing values and duplicates.\n"
            "- Study target distribution, feature distributions, outliers, correlations and feature-target relations.\n"
            "- Save a machine-readable EDA profile and labelled figures in `reports/figures/`.\n"
            "- تحقق من الشكل والأنواع والقيم المفقودة، ثم افهم علاقات الخصائص بالهدف قبل أي تدريب."
        ),
        code(
            BOOTSTRAP
            + '''
from IPython.display import display
from ml_playground import data, eda, registry

paths = data.project_paths()
config = data.load_project_config()
spec = registry.get_spec(config["project_id"])
frame = data.load_raw_dataset()

print("Project:", config["project_id"])
print("Shape:", frame.shape)
display(frame.head())
'''
        ),
        md(
            "### Dataset source / مصدر البيانات\n"
            f"- {spec.display_name}\n- {spec.public_url}\n\n"
            f"**Why this dataset?** {spec.why}\n\n"
            f"**Arabic:** تم اختيار هذه البيانات لأنها مناسبة لطبيعة الخوارزمية وتسمح باستكشاف علاقات ذات معنى."
        ),
        code(
            '''
profile = eda.profile_dataset(frame)
eda.save_json(profile, paths["reports"] / "eda_profile.json")
print("Shape:", profile["shape"])
print("Missing values:", {k: v for k, v in profile["missing_values"].items() if v})
print("Duplicate rows:", profile["duplicate_rows"])
print("Target type:", profile["target_type"])
print("IQR outliers:", profile["outlier_counts_iqr"])
print("Numerical features:", profile["numerical_features"])
print("Categorical features:", profile["categorical_features"])
'''
        ),
        code(
            '''
# Project-specific checks: these numbers decide which EDA questions matter.
target_column = frame["target"]
low_cardinality = target_column.nunique() <= 10
print("Algorithm:", spec.algorithm)
print("Target cardinality:", target_column.nunique())
if low_cardinality:
    print("Class shares:", target_column.astype(str).value_counts(normalize=True).round(3).to_dict())
else:
    print("Target spread:", target_column.describe().round(3).to_dict())
print("Strongest target correlations:", profile.get("top_target_correlations", {}))
'''
        ),
        md(
            "### Target analysis / تحليل الهدف\n"
            "Check class balance for classification or spread/skew for regression. A skewed target may need "
            "a log transform or a different metric; a rare class needs stratified splits and recall-focused metrics.\n\n"
            "في التصنيف ننظر إلى توازن الفئات، وفي الانحدار إلى التشتت والانحراف؛ الفئة النادرة تعني أن Accuracy وحدها مضللة."
        ),
        code(
            '''
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

fig, ax = plt.subplots(figsize=(7, 4))
target = frame["target"]
if target.nunique() > 10 and pd.api.types.is_numeric_dtype(target):
    sns.histplot(target, kde=True, ax=ax)
    ax.set_title("Target Distribution — continuous")
    ax.set_xlabel("Target")
else:
    counts = target.astype(str).value_counts()
    sns.barplot(x=counts.index, y=counts.values, ax=ax)
    ax.set_title("Target Distribution — classes")
    ax.set_xlabel("Target class")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=35)
plt.tight_layout()
plt.show()
'''
        ),
        md(
            "### Statistical summary / الملخص الإحصائي\n"
            "Numerical describe() exposes scale and skew; categorical describe() exposes category counts and diversity.\n\n"
            "الملخص يساعد على اكتشاف القيم غير المنطقية وفهم ما إذا كانت الميزات بحاجة إلى تحجيم أو تعويض."
        ),
        code(
            '''
display(frame.describe(include="all").T)
'''
        ),
        md(
            "### Visual EDA / الاستكشاف البصري\n"
            "Histograms reveal shape, boxplots reveal outliers, countplots reveal category imbalance, "
            "the heatmap reveals redundancy, and feature-target plots suggest which relations are useful.\n"
            "التوزيعات والصناديق والخريطة الحرارية ليست زينة؛ كل شكل يجيب عن سؤال محدد."
        ),
        code(
            '''
figure_paths = eda.plot_eda(frame, paths["figures"], spec.category)
print("Saved figures:")
for p in figure_paths:
    print(" -", p.relative_to(paths["root"]))
'''
        ),
        md(
            f"## What to look for in {spec.display_name} / ما الذي نبحث عنه في هذه البيانات؟\n"
            "- **Outliers:** compare boxplot dots with the IQR counts above. Are they errors or real extremes?\n"
            "- **Correlation:** high absolute correlation means redundancy, not causation.\n"
            "- **Target relation:** a visible trend supports a linear baseline; curved patterns motivate polynomial/tree models.\n"
            "- **Missing values:** decide imputation strategy before building the Pipeline.\n\n"
            f"**{spec.algorithm} lens:** {spec.why}\n\n"
            "الخطوة التالية هي التقسيم قبل أي تحجيم أو ترميز لمنع تسريب البيانات."
        ),
    ]
    return cells


def notebook_02(spec: object, knowledge: dict | None = None) -> list[nbf.NotebookNode]:
    """Preprocessing and feature engineering notebook cells."""
    cells = _header(spec, 2, "Preprocessing and Feature Engineering", "المعالجة المسبقة وهندسة الخصائص")
    cells.append(
        _educational_cell(
            spec, knowledge, "mistakes",
            "Preprocessing mistakes this algorithm punishes", "أخطاء المعالجة التي تضر بهذه الخوارزمية",
        )
    )
    cells += [
        md(
            "## Golden rule / القاعدة الذهبية\n"
            "Split FIRST. Every imputer, scaler and encoder is fitted inside the Pipeline on training data only.\n"
            "لا يجب حساب المتوسط أو الحدود أو الفئات من بيانات الاختبار؛ لذلك نقسم أولاً ثم نبني الـ Pipeline."
        ),
        code(
            BOOTSTRAP
            + f'''
from ml_playground import data, preprocessing

PROJECT_ID = {spec.project_id!r}
paths = data.project_paths()
spec = data.load_project_config()
frame = data.load_raw_dataset()
split = preprocessing.prepare_split(frame, PROJECT_ID, spec["category"])
preprocessing.save_split(split, paths["root"])

print("Train:", split["X_train"].shape, "Test:", split["X_test"].shape)
print("Stratified:", split["stratified"], "random_state:", split["random_state"])
print("Numeric features:", split["numeric_features"])
print("Categorical features:", split["categorical_features"])
'''
        ),
        md(
            "### Engineered features / الخصائص المهندسة\n"
            "Only deterministic row-wise features are added here. Fitted transformations stay inside the Pipeline.\n\n"
            "الخصائص التي تعتمد على صف واحد فقط لا تسبب تسريباً؛ أما تحجيم القيم أو تعويضها فيجب أن يتعلم من التدريب فقط."
        ),
        code(
            '''
added = [c for c in split["X_train"].columns if c not in frame.columns]
print("Added by feature engineering:", added)
print(split["X_train"][added].describe().T if added else "No new columns for this project.")
'''
        ),
        md(
            "### ColumnTransformer / معالجة النوعين بشكل منفصل\n"
            "Numerical features get median imputation + scaling; categorical features get mode imputation + one-hot encoding. "
            "`handle_unknown='ignore'` prevents a rare test category from crashing prediction.\n\n"
            "المسارات مختلفة لأن الخصائص الرقمية تحتاج تحجيماً والفئوية تحتاج ترميزاً."
        ),
        code(
            '''
preprocessor = preprocessing.make_preprocessor(split["X_train"], PROJECT_ID)
X_train_t = preprocessor.fit_transform(split["X_train"])
X_test_t = preprocessor.transform(split["X_test"])
print("Transformed shapes:", X_train_t.shape, X_test_t.shape)
print("Feature names after transformation:", len(preprocessing.transformed_feature_names(preprocessor)))
'''
        ),
        code(
            '''
# Show the fitted paths actually used for THIS project.
for name, transformer, columns in preprocessor.transformers_:
    if name == "remainder":
        continue
    steps = getattr(transformer, "named_steps", None)
    step_names = list(steps) if steps is not None else [type(transformer).__name__]
    print(f"{name}: {len(columns)} input columns -> steps {step_names}")
'''
        ),
        md(
            "### Train/test distribution check / فحص توزيع التقسيم\n"
            "For classification we verify that class proportions are similar. For regression we verify that the target range "
            "is represented in both sets. For unsupervised projects there is no split by default; see the note below.\n\n"
            "التحقق من التقسيم لا يلغي التحقق من التسريب؛ بل يكمله."
        ),
        code(
            '''
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pathlib import Path

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
if split["stratified"]:
    pd.concat([
        split["y_train"].rename("train").value_counts(normalize=True).rename_axis("class").reset_index(name="share").assign(set="train"),
        split["y_test"].rename("test").value_counts(normalize=True).rename_axis("class").reset_index(name="share").assign(set="test"),
    ]).pivot(index="class", columns="set", values="share").plot(kind="bar", ax=axes[0])
    axes[0].set_title("Class proportions after stratified split")
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Share")
else:
    axes[0].hist(split["y_train"], bins=30, alpha=0.7, label="train")
    axes[0].hist(split["y_test"], bins=30, alpha=0.7, label="test")
    axes[0].set_title("Target distribution after split")
    axes[0].set_xlabel("Target")
    axes[0].set_ylabel("Count")
    axes[0].legend()
numeric_cols = split["X_train"].select_dtypes(include="number").columns
if len(numeric_cols):
    sns.histplot(split["X_train"][numeric_cols[0]], ax=axes[1], kde=True)
    axes[1].set_title(f"Training feature: {numeric_cols[0]}")
    axes[1].set_xlabel("Feature value")
    axes[1].set_ylabel("Count")
else:
    axes[1].text(0.5, 0.5, "No numeric feature to plot", ha="center", va="center")
    axes[1].set_title("No numeric feature in this dataset")
fig.tight_layout()
out = paths["figures"] / "split_check.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=140)
plt.show()
'''
        ),
        md(
            "## Unsupervised note / ملاحظة التعلم غير المشرف\n"
            "Clustering and dimensionality reduction usually fit on all available feature rows because there is no label "
            "to stratify. The scaler is still fitted inside the Pipeline on exactly the data passed to `fit`. "
            "Any label used later is external validation only.\n\n"
            "للتجميع وتقليل الأبعاد لا يوجد هدف للتقسيم الطبقي؛ لكن منع التسريب يبقى ضرورياً داخل الـ Pipeline."
        ),
        code(
            '''
report = {
    "project_id": PROJECT_ID,
    "stratified": split["stratified"],
    "numeric_features": split["numeric_features"],
    "categorical_features": split["categorical_features"],
    "train_shape": list(split["X_train"].shape),
    "test_shape": list(split["X_test"].shape),
    "transformed_train_shape": list(X_train_t.shape),
    "leakage_note": "Transformer fit happened after the split; CV will refit it inside each fold.",
}
preprocessing.save_json(report, paths["reports"] / "preprocessing_report.json")
print("Saved reports/preprocessing_report.json")
'''
        ),
        md(
            f"## Leakage verdict for {spec.algorithm} / حكم التسريب لهذه الخوارزمية\n\n"
            f"The saved report above proves that transformers were fitted after the split. "
            f"GridSearchCV will clone this preprocessor and refit it inside every CV fold.\n\n"
            f"**Project reason:** {spec.why}\n\n"
            "التقرير المحفوظ يثبت أن التعويض والتحجيم والترميز تعلّمت من التدريب فقط، "
            "والتحقق المتبادل يعيد تعلمها داخل كل طية."
        ),
    ]
    return cells


def notebook_03(spec: object, category: str, knowledge: dict | None = None) -> list[nbf.NotebookNode]:
    """Model training and evaluation notebook cells."""
    cells = _header(spec, 3, "Model Training and Evaluation", "تدريب النموذج وتقييمه")
    cells.append(
        _educational_cell(
            spec, knowledge, "hyperparameters",
            "Parameters this search actually changes", "المعلمات التي يغيّرها البحث فعلياً",
        )
    )
    if category in {"regression", "classification"}:
        cells += [
            md(
                "## Pipeline + Cross-validation / المسار والتحقق المتبادل\n"
                "The Pipeline includes preprocessing and the estimator. GridSearchCV refits preprocessing inside every CV fold, "
                "so validation statistics never leak into training.\n\n"
                "الضبط يتم داخل الـ Pipeline؛وبالتالي كل طية CV تعيد تعلم التحجيم والترميز من بيانات التدريب الخاصة بها."
            ),
            code(
                BOOTSTRAP + f'''
from ml_playground import data, evaluation, models, preprocessing, training, visualization

PROJECT_ID = {spec.project_id!r}
CATEGORY = {category!r}
paths = data.project_paths()
X_train, X_test, y_train, y_test = preprocessing.load_split_files(paths["root"])

pipeline = models.build_supervised_pipeline(PROJECT_ID, X_train)
grid = models.get_param_grid(PROJECT_ID)
print("Parameter grid for this project:", grid)
search = training.tune_supervised(pipeline, grid, X_train, y_train, CATEGORY)
best_model = search.best_estimator_
print("Best parameters:", search.best_params_)
print("Best CV score:", search.best_score_)
'''
            ),
            md(
                "### Test-set evaluation / تقييم على بيانات الاختبار\n"
                "The test set is used ONCE, after choosing hyperparameters. Regression reports MAE/RMSE/R²(adjusted); "
                "classification reports precision/recall/F1, confusion matrix and probability-based AUC where available.\n\n"
                "لا نستخدم الاختبار لاختيار المعلمة؛ هذا هو الفرق بين التقييم والتسريب."
            ),
            code(
                '''
predictions = best_model.predict(X_test)
if CATEGORY == "regression":
    from sklearn.linear_model import LinearRegression
    n_features = X_train.shape[1]
    metrics = evaluation.regression_metrics(y_test, predictions, n_features)
else:
    probabilities = None
    if hasattr(best_model, "predict_proba"):
        probabilities = best_model.predict_proba(X_test)
    metrics = evaluation.classification_metrics(y_test, predictions, probabilities)
evaluation.save_metrics(paths["root"], "final_test", metrics)
print(metrics)
'''
            ),
            code(
                '''
import pandas as pd
cv_results = pd.DataFrame(search.cv_results_)
cols = [c for c in ["params", "mean_test_score", "std_test_score", "mean_train_score"] if c in cv_results]
display(cv_results[cols].sort_values("mean_test_score", ascending=False).head(8))
'''
            ),
            code(
                '''
if CATEGORY == "regression":
    visualization.plot_regression_diagnostics(y_test, predictions, paths["figures"])
else:
    visualization.plot_confusion_matrix(
        metrics["confusion_matrix"], metrics["classes"],
        paths["figures"] / "confusion_matrix.png", "Test Confusion Matrix",
    )
    if "probabilities" in globals() and probabilities is not None:
        visualization.plot_probability_curves(y_test, probabilities, metrics["classes"], paths["figures"])
training.save_model(best_model, paths["root"])
print("Saved models/model.joblib and reports/metrics.json")
'''
            ),
        ]
    else:
        cells += [
            md(
                "## Unsupervised tuning / ضبط التعلم غير المشرف\n"
                "There is no supervised `score()` to feed GridSearchCV, so candidates are compared with internal scores: "
                "Silhouette/DB/CH for clustering and Trustworthiness for embeddings. Labels, when present, are used only "
                "for external validation after fitting.\n\n"
                "لا يوجد هدف للتوجيه؛ لذلك نختار المعلمات بمقاييس داخلية مثل Silhouette و Trustworthiness."
            ),
            code(
                BOOTSTRAP + f'''
from ml_playground import data, evaluation, models, training, visualization

PROJECT_ID = {spec.project_id!r}
CATEGORY = {category!r}
paths = data.project_paths()
frame = data.load_raw_dataset()
features = frame.drop(columns=["target"])
labels_for_reporting = frame["target"]

base_pipeline = models.build_unsupervised_pipeline(PROJECT_ID, features)
unsupervised_grid = models.get_param_grid(PROJECT_ID)
print("Parameter grid for this project:", unsupervised_grid)
best_model, best_params, results = training.tune_unsupervised_manual(
    base_pipeline, features, labels_for_reporting, CATEGORY, unsupervised_grid
)
print("Best parameters:", best_params)
print("Best selection score:", results[0]["selection_score"])
'''
            ),
            code(
                '''
import pandas as pd
import json
training.save_model(best_model, paths["root"])
pd.DataFrame(results)[["params", "selection_score"]].head(10)
'''
            ),
            code(
                '''
fitted, transformed, output = training.output_from_fitted(best_model, features, CATEGORY)
if CATEGORY == "clustering":
    metrics = evaluation.clustering_metrics(transformed, output)
    visualization.plot_clustering_results(transformed, output, metrics, paths["figures"])
    cluster_profile = frame.assign(cluster=output).groupby("cluster").mean(numeric_only=True)
    display(cluster_profile)
else:
    metrics = evaluation.dimred_metrics(transformed, output, labels_for_reporting,
                                        model=fitted.named_steps["model"])
    visualization.plot_dimred_results(
        output, labels_for_reporting, paths["figures"],
        f"{PROJECT_ID}: 2D embedding coloured by label",
    )
    if "Explained_Variance_Ratio" in metrics:
        visualization.plot_explained_variance(
            metrics["Explained_Variance_Ratio"], paths["figures"] / "explained_variance.png"
        )
evaluation.save_metrics(paths["root"], "final_unsupervised", metrics)
visualization.plot_tuning_results(
    results, paths["figures"] / "parameter_tuning.png", "Unsupervised Parameter Selection"
)
print(metrics)
'''
            ),
        ]
    cells += [
        md(
            f"## Interpretation prompt for {spec.algorithm} / سؤال التفسير لهذه الخوارزمية\n"
            "Which metric improved, and did the improvement come from a meaningful structural change or from a "
            "parameter that merely reshaped the objective? Record the trade-off in your own words.\n\n"
            f"**Dataset-specific question:** did {spec.display_name} reward the assumption described in "
            f"`{spec.project_id}/README.md` section 11, or did it expose a limitation?\n\n"
            "حاول تفسير التحسن بمصطلحات المشكلة الحقيقية، وليس فقط بأرقام المقاييس."
        )
    ]
    return cells


def notebook_04(spec: object, category: str, knowledge: dict | None = None) -> list[nbf.NotebookNode]:
    """Model interpretation notebook cells."""
    cells = _header(spec, 4, "Model Interpretation", "تفسير النموذج")
    cells.append(
        _educational_cell(
            spec, knowledge, "disadvantages",
            "Limits you must respect when interpreting", "حدود يجب احترامها عند التفسير",
        )
    )
    if category in {"regression", "classification"}:
        cells += [
            md(
                "## Why interpretation? / لماذا التفسير؟\n"
                "A coefficient says direction and magnitude under the model; an impurity importance says how much a "
                "feature reduced training error. Neither proves causality. Use permutation importance for a test-set check.\n\n"
                "المعامل يعكس اتجاه التأثير داخل النموذج؛ والأهمية تعكس تقليل الخطأ أثناء التدريب؛ ولا يُعدّ أي منهما دليلاً سببياً."
            ),
            code(
                BOOTSTRAP + f'''
from ml_playground import data, models, preprocessing, training, visualization
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, StratifiedKFold

PROJECT_ID = {spec.project_id!r}
CATEGORY = {category!r}
paths = data.project_paths()
model = training.load_model(paths["root"])
X_train, X_test, y_train, y_test = preprocessing.load_split_files(paths["root"])
estimator = model.named_steps["model"]
feature_names = preprocessing.transformed_feature_names(model.named_steps["preprocessor"])

info = models.feature_importance(estimator)
if info:
    kind, values = info
    if len(feature_names) != len(values):
        feature_names = [f"transformed_{{i}}" for i in range(len(values))]
    visualization.plot_feature_importance(
        feature_names, values, paths["figures"] / "model_interpretation.png",
        f"{{PROJECT_ID}}: {{kind.replace('_', ' ')}}",
    )
    print("Model-specific importance:", kind)
else:
    scoring = "r2" if CATEGORY == "regression" else "f1_weighted"
    result = permutation_importance(model, X_test, y_test, scoring=scoring,
                                    n_repeats=3, random_state=42, n_jobs=1)
    visualization.plot_feature_importance(
        [str(c) for c in X_test.columns], result.importances_mean,
        paths["figures"] / "model_interpretation.png",
        "Permutation importance on test set (drop in score)",
    )
    print("Permutation importance used: this estimator has no simple coefficient/importance attribute.")
'''
            ),
            code(
                '''
from IPython.display import Image, display
display(Image(filename=str(paths["figures"] / "model_interpretation.png")))
'''
            ),
        ]
        if spec.project_id.startswith("c04"):
            cells += [
                md(
                    "### Print the actual rules / اطبع القواعد الفعلية\n"
                    "A pruned tree can be exported as text. This is the clearest interpretation available in this repository.\n\n"
                    "الشجرة المقلّمة تعطي قواعد IF/ELSE يمكن لغير التقني قراءتها."
                ),
                code(
                    '''
from sklearn.tree import export_text
print(export_text(estimator, feature_names=feature_names, max_depth=5))
'''
                ),
            ]
        cells += [
            md(
                "## Caveats / تحذيرات\n"
                "- Coefficients of one-hot columns compare a category with the dropped reference behaviour.\n"
                "- Correlated predictors share importance unpredictably.\n"
                "- Polynomial coefficients refer to expanded terms, not original features.\n\n"
                "التفسير يجب أن يبقى ضمن حدود النموذج والبيانات؛ لا نستنتج سببية من ارتباط."
            )
        ]
    elif category == "clustering":
        cells += [
            md(
                "## Cluster interpretation / تفسير المجموعات\n"
                "Profile each cluster with feature means, inspect the scatter, and compare external labels after the fact. "
                "A high external agreement suggests the distance structure was meaningful.\n\n"
                "نصف كل مجموعة بمتوسطات خصائصها، ثم نقارن بالتسميات الحقيقية بعد التدريب فقط."
            ),
            code(
                BOOTSTRAP + f'''
from ml_playground import data, evaluation, models, training, visualization
from IPython.display import Image, display

PROJECT_ID = {spec.project_id!r}
paths = data.project_paths()
frame = data.load_raw_dataset()
features = frame.drop(columns=["target"])
model = training.load_model(paths["root"])
_, transformed, labels = training.output_from_fitted(model, features, "clustering")
profile = frame.assign(cluster=labels).groupby("cluster").mean(numeric_only=True)
display(profile)
metrics = evaluation.clustering_metrics(transformed, labels)
print("Internal metrics:", metrics)
display(Image(filename=str(paths["figures"] / "cluster_scatter.png")))
'''
            ),
            code(
                '''
import pandas as pd
contingency = pd.crosstab(frame["target"].astype(str), pd.Series(labels).astype(str), normalize="index")
display(contingency.round(3))
print("Rows are true labels; columns are fitted cluster ids. Diagonal dominance supports external validity.")
'''
            ),
        ]
    else:
        cells += [
            md(
                "## Embedding interpretation / تفسير التضمين\n"
                "For PCA inspect explained variance and loadings. For t-SNE/UMAP inspect neighbourhood preservation and "
                "parameter sensitivity. Axes in nonlinear embeddings have NO unit meaning.\n\n"
                "في PCA نقرأ نسبة التباين؛ وفي t-SNE/UMAP نقرأ مدى حفظ الجوار؛ ومحاور الرسم لا تقيس وحدة حقيقية."
            ),
            code(
                BOOTSTRAP + f'''
from ml_playground import data, evaluation, models, training, visualization
from IPython.display import Image, display

PROJECT_ID = {spec.project_id!r}
paths = data.project_paths()
frame = data.load_raw_dataset()
features = frame.drop(columns=["target"])
model = training.load_model(paths["root"])
_, transformed, embedding = training.output_from_fitted(model, features, "dimensionality_reduction")
metrics = evaluation.dimred_metrics(transformed, embedding, frame["target"],
                                    model=model.named_steps["model"])
print(metrics)
display(Image(filename=str(paths["figures"] / "embedding_2d.png")))
'''
            ),
            code(
                '''
if "Explained_Variance_Ratio" in metrics:
    visualization.plot_explained_variance(
        metrics["Explained_Variance_Ratio"], paths["figures"] / "interpret_explained_variance.png"
    )
    display(Image(filename=str(paths["figures"] / "interpret_explained_variance.png")))
else:
    print("Nonlinear embedding: explained variance is undefined; trustworthiness and label agreement are the evidence.")
'''
            ),
        ]
    cells += [
        code(
            '''
import json
metrics_path = paths["reports"] / "metrics.json"
if metrics_path.is_file():
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    run_name = "final_test" if "final_test" in saved else "final_unsupervised"
    visible = {
        k: v for k, v in saved[run_name].items()
        if k not in {"confusion_matrix", "classes", "Explained_Variance_Ratio"}
    }
    print(f"Actual saved {run_name} metrics for {PROJECT_ID}:")
    print(json.dumps(visible, ensure_ascii=False, indent=2, default=str)[:1600])
else:
    print("No metrics file yet: run src/train.py before interpreting.")
'''
        ),
        md(
            f"## Final reflection for {spec.algorithm} on {spec.display_name} / تأمل نهائي\n"
            "1. What did the model learn that you could see in EDA?\n"
            "2. Which limitation is most likely to hurt deployment?\n"
            "3. What would you change with more time or better data?\n\n"
            f"**Project-specific prompt:** {spec.why}\n\n"
            "دوّن الإجابات في `reports/NOTES.md`؛ التفسير جزء من العمل العلمي وليس ترفاً."
        ),
    ]
    return cells
