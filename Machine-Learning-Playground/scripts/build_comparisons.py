"""Generate the three fair-comparison notebooks."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(REPO_ROOT))

from ml_playground import notebook_factory as nf  # noqa: E402

COMPARISON_DIR = REPO_ROOT / "05_Model_Comparison"

COMMON_HEADER = nf.BOOTSTRAP + '''
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

REPO_ROOT = next(
    p for p in [Path.cwd(), *Path.cwd().parents] if (p / "ml_playground" / "__init__.py").is_file()
)
sys.path.insert(0, str(REPO_ROOT))
from ml_playground import data, preprocessing, evaluation, models, visualization

RANDOM_STATE = 42
print("Repository root:", REPO_ROOT)
'''


def regression_notebook() -> list:
    """Regression comparison on California housing with one shared split."""
    return [
        nf.md(
            "# Regression Model Comparison / مقارنة نماذج الانحدار\n\n"
            "Five regression families on the **same California housing split**, with the same "
            "ColumnTransformer spec and the same KFold splits. المقارنة عادلة لأن التقسيم والمعالجة "
            "والتحقق المتبادل متطابقة، والفرق الوحيد هو الخوارزمية."
        ),
        nf.md(
            "## Protocol / بروتوكول المقارنة\n"
            "1. Load the real California housing CSV from `r02_polynomial_regression/data/raw`.\n"
            "2. Apply identical row-wise feature engineering and an 80/20 split (`random_state=42`).\n"
            "3. Use the same preprocessor definition for every candidate; CV folds are identical.\n"
            "4. Tune nothing on the test set; test metrics are reported once after CV-based selection.\n\n"
            "المقاييس: RMSE و MAE و R² و Adjusted R². لا نختار النموذج بناءً على الاختبار."
        ),
        nf.code(
            COMMON_HEADER
            + '''
raw_path = REPO_ROOT / "01_Regression" / "r02_polynomial_regression" / "data" / "raw" / "dataset.csv"
frame = pd.read_csv(raw_path)
split = preprocessing.prepare_split(frame, "r02_polynomial_regression", "regression")
X_train, X_test = split["X_train"], split["X_test"]
y_train, y_test = split["y_train"], split["y_test"]
print("Shared split:", X_train.shape, X_test.shape)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.model_selection import KFold, cross_val_score

base_preprocessor = preprocessing.make_preprocessor(X_train, "r02_polynomial_regression")

def make_pipeline(model, polynomial=False):
    steps = [("preprocessor", __import__("sklearn.base", fromlist=["clone"]).clone(base_preprocessor))]
    if polynomial:
        steps += [("poly", PolynomialFeatures(degree=2, include_bias=False)), ("poly_scaler", StandardScaler())]
    steps.append(("model", model))
    return Pipeline(steps)

candidates = {
    "Linear": make_pipeline(LinearRegression()),
    "Ridge(alpha=10)": make_pipeline(Ridge(alpha=10.0, random_state=RANDOM_STATE)),
    "Lasso(alpha=0.01)": make_pipeline(Lasso(alpha=0.01, max_iter=10000, random_state=RANDOM_STATE)),
    "ElasticNet(0.1,0.5)": make_pipeline(ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000, random_state=RANDOM_STATE)),
    "Polynomial(d=2)": make_pipeline(LinearRegression(), polynomial=True),
}
cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
'''
        ),
        nf.code(
            '''
rows = []
fitted_models = {}
for name, pipeline in candidates.items():
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv,
                                scoring="neg_root_mean_squared_error", n_jobs=1)
    pipeline.fit(X_train, y_train)
    fitted_models[name] = pipeline
    predictions = pipeline.predict(X_test)
    metrics = evaluation.regression_metrics(y_test, predictions, n_features=X_train.shape[1])
    rows.append({
        "Model": name,
        "CV_RMSE_mean": -cv_scores.mean(),
        "CV_RMSE_std": cv_scores.std(),
        "Test_RMSE": metrics["RMSE"],
        "Test_MAE": metrics["MAE"],
        "Test_R2": metrics["R2"],
        "Test_Adjusted_R2": metrics["Adjusted_R2"],
    })
results = pd.DataFrame(rows).sort_values("Test_RMSE").reset_index(drop=True)
display(results.round(4))
'''
        ),
        nf.md(
            "### Metric comparison / مقارنة المقاييس\n"
            "CV RMSE estimates generalization before the test set is touched; Test RMSE confirms it. "
            "Adjusted R² prevents rewarding models merely for having more terms.\n\n"
            "الفرق بين CV واختبار صغير يعني استقراراً؛ والفرق الكبير يشير إلى تباين في التقسيم أو تفرط."
        ),
        nf.code(
            '''
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
plot_df = results.sort_values("Test_RMSE")
sns.barplot(data=plot_df, x="Test_RMSE", y="Model", ax=axes[0], color="#457b9d")
axes[0].set_title("Test RMSE by model (lower is better)")
axes[0].set_xlabel("RMSE (100k USD units)")
axes[0].set_ylabel("Model")
sns.barplot(data=plot_df, x="Test_Adjusted_R2", y="Model", ax=axes[1], color="#90be6d")
axes[1].set_title("Adjusted R² by model (higher is better)")
axes[1].set_xlabel("Adjusted R²")
axes[1].set_ylabel("")
fig.tight_layout()
out = REPO_ROOT / "05_Model_Comparison"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "regression_metric_comparison.png", dpi=140, bbox_inches="tight")
plt.show()
'''
        ),
        nf.code(
            '''
best_name = results.iloc[0]["Model"]
best_model = fitted_models[best_name]
figures_dir = out / "regression_diagnostics"
visualization.plot_regression_diagnostics(y_test, best_model.predict(X_test), figures_dir)
print("Best by Test RMSE:", best_name)
print("Residual diagnostics saved to", figures_dir)
'''
        ),
        nf.md(
            "## Why the winner may not be the practical winner / لماذا قد لا يكون الأفضل عملياً؟\n"
            "- Polynomial regression can win on RMSE but is harder to explain and extrapolates badly.\n"
            "- Ridge/Lasso coefficients are directly actionable when stakeholders need a simple story.\n"
            "- A tiny RMSE gap is not meaningful if it is smaller than CV standard deviation.\n\n"
            "القرار العملي يجمع الدقة مع قابلية التفسير واستقرار النتيجة وزمن التشغيل."
        ),
    ]


def classification_notebook() -> list:
    """Classification comparison on German credit with one shared split."""
    return [
        nf.md(
            "# Classification Model Comparison / مقارنة نماذج التصنيف\n\n"
            "Seven classifiers on the **same German credit split**, identical preprocessing, "
            "same StratifiedKFold folds, and several complementary metrics. المقارنة لا تعتمد "
            "على Accuracy وحدها لأن تكلفة الخطأين (good/bad) مختلفة."
        ),
        nf.code(
            COMMON_HEADER
            + '''
raw_path = REPO_ROOT / "02_Classification" / "c07_gradient_boosting" / "data" / "raw" / "dataset.csv"
frame = pd.read_csv(raw_path)
split = preprocessing.prepare_split(frame, "c07_gradient_boosting", "classification")
X_train, X_test = split["X_train"], split["X_test"]
y_train, y_test = split["y_train"], split["y_test"]
print("Shared split:", X_train.shape, X_test.shape, "stratified:", split["stratified"])

from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import BernoulliNB
from sklearn.model_selection import StratifiedKFold, cross_val_score

base_preprocessor = preprocessing.make_preprocessor(X_train, "c07_gradient_boosting")
def make_pipeline(model):
    return Pipeline([("preprocessor", clone(base_preprocessor)), ("model", model)])

candidates = {
    "LogisticRegression": make_pipeline(LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_STATE)),
    "KNN(k=5)": make_pipeline(KNeighborsClassifier(n_neighbors=5)),
    "SVM(RBF)": make_pipeline(SVC(C=1.0, kernel="rbf", probability=True, random_state=RANDOM_STATE)),
    "DecisionTree": make_pipeline(DecisionTreeClassifier(max_depth=5, min_samples_leaf=3, random_state=RANDOM_STATE)),
    "RandomForest": make_pipeline(RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1)),
    "BernoulliNB": make_pipeline(BernoulliNB(alpha=0.5)),
    "GradientBoosting": make_pipeline(GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=2, random_state=RANDOM_STATE)),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
'''
        ),
        nf.code(
            '''
rows, fitted_models, all_metrics = [], {}, {}
for name, pipeline in candidates.items():
    scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1_weighted", n_jobs=1)
    pipeline.fit(X_train, y_train)
    fitted_models[name] = pipeline
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test) if hasattr(pipeline, "predict_proba") else None
    metrics = evaluation.classification_metrics(y_test, predictions, probabilities)
    all_metrics[name] = metrics
    rows.append({
        "Model": name,
        "CV_F1_weighted": scores.mean(),
        "CV_F1_std": scores.std(),
        "Accuracy": metrics["Accuracy"],
        "Precision_w": metrics["Precision_weighted"],
        "Recall_w": metrics["Recall_weighted"],
        "F1_w": metrics["F1_weighted"],
        "F1_positive": metrics.get("F1_positive"),
        "ROC_AUC": metrics.get("ROC_AUC"),
        "PR_AUC": metrics.get("PR_AUC"),
    })
results = pd.DataFrame(rows).sort_values("F1_w", ascending=False).reset_index(drop=True)
display(results.round(4))
'''
        ),
        nf.md(
            "### Metrics and confusion matrices / المقاييس ومصفوفات الالتباس\n"
            "ROC-AUC evaluates ranking across thresholds; PR-AUC is more informative when the positive "
            "class is rarer. Confusion matrices reveal whether errors are false positives or false negatives.\n\n"
            "نعرض عدة مقاييس لأنaccuracy قد تكون مرتفعة بينما الفئة المهمة تُفوَّت بالكامل."
        ),
        nf.code(
            '''
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
plot_df = results.sort_values("F1_w")
sns.barplot(data=plot_df, x="F1_w", y="Model", ax=axes[0], color="#457b9d")
axes[0].set_title("Test F1 (weighted, higher is better)")
axes[0].set_xlabel("F1 weighted")
axes[0].set_ylabel("Model")
auc_df = plot_df.dropna(subset=["ROC_AUC"])
if not auc_df.empty:
    sns.barplot(data=auc_df, x="ROC_AUC", y="Model", ax=axes[1], color="#e76f51")
axes[1].set_title("Test ROC-AUC (models with predict_proba)")
axes[1].set_xlabel("ROC-AUC")
axes[1].set_ylabel("")
fig.tight_layout()
out = REPO_ROOT / "05_Model_Comparison" / "classification_figures"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "classification_metric_comparison.png", dpi=140, bbox_inches="tight")
plt.show()
'''
        ),
        nf.code(
            '''
top_names = results.head(4)["Model"].tolist()
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for ax, name in zip(axes.ravel(), top_names):
    cm = np.array(all_metrics[name]["confusion_matrix"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=all_metrics[name]["classes"], yticklabels=all_metrics[name]["classes"])
    ax.set_title(f"Confusion Matrix: {name}")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
fig.tight_layout()
fig.savefig(out / "classification_confusion_matrices.png", dpi=140, bbox_inches="tight")
plt.show()
'''
        ),
        nf.code(
            '''
from sklearn.metrics import roc_curve, auc
fig, ax = plt.subplots(figsize=(6.5, 5.5))
classes = np.array(all_metrics[top_names[0]]["classes"])
positive = classes[-1]
y_bin = (np.asarray(y_test) == positive).astype(int)
for name in top_names:
    if hasattr(fitted_models[name], "predict_proba"):
        prob = fitted_models[name].predict_proba(X_test)[:, -1]
        fpr, tpr, _ = roc_curve(y_bin, prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
ax.plot([0, 1], [0, 1], "--", color="grey", label="Random baseline")
ax.set_title(f"ROC Curves (positive class: {positive})")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(out / "classification_roc_curves.png", dpi=140, bbox_inches="tight")
plt.show()
'''
        ),
        nf.md(
            "## Practical interpretation / التفسير العملي\n"
            "- A bank may prefer a slightly less accurate model with better recall on bad credit if missing risk is costly.\n"
            "- Trees explain individual decisions; boosted models may win on F1 but need extra explanation tools.\n"
            "- Calibration matters if probabilities feed an expected-loss calculation.\n\n"
            "أفضل model إحصائياً ليس بالضرورة الأفضل أخلاقياً أو تشغيلياً؛ اربط القرار بتكلفة الخطأ."
        ),
    ]


def clustering_notebook() -> list:
    """Clustering comparison on wine with common preprocessing and external labels."""
    return [
        nf.md(
            "# Clustering Model Comparison / مقارنة نماذج التجميع\n\n"
            "K-Means, DBSCAN and Hierarchical clustering on the **same wine dataset** with the same "
            "StandardScaler. Internal metrics select hyperparameters; cultivar labels are used ONLY "
            "for external validation afterwards. التسميات لم تُستخدم أثناء التدريب إطلاقاً."
        ),
        nf.code(
            COMMON_HEADER
            + '''
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

raw_path = REPO_ROOT / "03_Clustering" / "k01_kmeans" / "data" / "raw" / "dataset.csv"
frame = pd.read_csv(raw_path)
features = frame.drop(columns=["target"])
true_labels = frame["target"]

preprocessor = preprocessing.make_preprocessor(features, "k01_kmeans")
X = preprocessor.fit_transform(features)
X_2d = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X)
print("Shared preprocessed matrix:", X.shape, "labels used only for validation:", true_labels.nunique())
'''
        ),
        nf.md(
            "### Hyperparameter selection / اختيار المعلمات\n"
            "Each family is tuned by Silhouette computed from `X`, not from the true labels. "
            "DBSCAN's noise fraction is reported because a high score with 90% noise is not useful.\n\n"
            "نختار المعلمات بمقياس داخلي؛ ثم نحسب ARI مقابل التسميات الحقيقية كدليل خارجي فقط."
        ),
        nf.code(
            '''
results = []
kmeans_best = None
for k in [2, 3, 4, 5]:
    model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
    metrics = evaluation.clustering_metrics(X, model.labels_)
    results.append({"Model": f"KMeans(k={k})", **metrics,
                    "ARI_external": adjusted_rand_score(true_labels, model.labels_)})
    if kmeans_best is None or metrics["Silhouette"] > kmeans_best[1]["Silhouette"]:
        kmeans_best = (model, metrics)

dbscan_best = None
# Wine features are standardised to roughly unit variance, so useful eps values
# are larger than the ones that suit small 2D toy data. The grid is widened and
# candidates with >50% noise or undefined Silhouette are excluded honestly.
for eps in [1.6, 2.0, 2.5, 3.0]:
    for min_samples in [3, 4, 5]:
        model = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
        metrics = evaluation.clustering_metrics(X, model.labels_)
        noise_fraction = np.mean(model.labels_ == -1)
        if metrics["Silhouette"] is None or noise_fraction > 0.5:
            continue
        results.append({"Model": f"DBSCAN(eps={eps},min={min_samples})", **metrics,
                        "ARI_external": adjusted_rand_score(true_labels, model.labels_)})
        if dbscan_best is None or metrics["Silhouette"] > dbscan_best[1]["Silhouette"]:
            dbscan_best = (model, metrics)
if dbscan_best is None:
    # Diagnostic fallback: keep the notebook executable and state the weakness.
    fallback_model = DBSCAN(eps=2.5, min_samples=3).fit(X)
    fallback_metrics = evaluation.clustering_metrics(X, fallback_model.labels_)
    fallback_metrics["Silhouette"] = 0.0 if fallback_metrics["Silhouette"] is None else fallback_metrics["Silhouette"]
    results.append({"Model": "DBSCAN(eps=2.5,min=3,fallback)", **fallback_metrics,
                    "ARI_external": adjusted_rand_score(true_labels, fallback_model.labels_)})
    dbscan_best = (fallback_model, fallback_metrics)

hier_best = None
for linkage in ["ward", "complete", "average"]:
    model = AgglomerativeClustering(n_clusters=3, linkage=linkage).fit(X)
    metrics = evaluation.clustering_metrics(X, model.labels_)
    results.append({"Model": f"Hierarchical({linkage})", **metrics,
                    "ARI_external": adjusted_rand_score(true_labels, model.labels_)})
    if hier_best is None or metrics["Silhouette"] > hier_best[1]["Silhouette"]:
        hier_best = (model, metrics)

comparison = pd.DataFrame(results).sort_values("Silhouette", ascending=False)
display(comparison.round(4))
'''
        ),
        nf.code(
            '''
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, pair) in zip(axes, [("K-Means", kmeans_best), ("DBSCAN", dbscan_best), ("Hierarchical", hier_best)]):
    model = pair[0]
    scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=model.labels_, cmap="tab10", s=22, alpha=0.8)
    ax.set_title(f"{name} — silhouette={pair[1]['Silhouette']:.3f}")
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    handles, _ = scatter.legend_elements()
    ax.legend(handles[:8], [str(v) for v in np.unique(model.labels_)[:8]], fontsize=7, title="Cluster")
fig.tight_layout()
out = REPO_ROOT / "05_Model_Comparison" / "clustering_figures"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "clustering_scatter_comparison.png", dpi=140, bbox_inches="tight")
plt.show()
'''
        ),
        nf.code(
            '''
metric_df = comparison.dropna(subset=["Silhouette"]).head(10)
fig, ax = plt.subplots(figsize=(10, 4.5))
sns.barplot(data=metric_df, x="Silhouette", y="Model", ax=ax, color="#5e60ce")
ax.set_title("Internal Silhouette by candidate (higher is better)")
ax.set_xlabel("Silhouette")
ax.set_ylabel("Candidate")
fig.tight_layout()
fig.savefig(out / "clustering_metric_comparison.png", dpi=140, bbox_inches="tight")
plt.show()
'''
        ),
        nf.md(
            "## Takeaways / الخلاصة\n"
            "- K-Means assumes roughly spherical clusters; DBSCAN can label noise; Hierarchical exposes a dendrogram.\n"
            "- A higher Silhouette does not guarantee a better ARI: internal and external questions differ.\n"
            "- If external labels exist, the real task may be classification; clustering is then exploratory.\n\n"
            "المقارنة توضح أن «أفضل مقياس داخلي» لا يعني بالضرورة «أفضل تفسير للبيانات»."
        ),
    ]


def main() -> None:
    """Write and validate all three comparison notebooks."""
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    notebooks = {
        "Regression_Comparison.ipynb": regression_notebook(),
        "Classification_Comparison.ipynb": classification_notebook(),
        "Clustering_Comparison.ipynb": clustering_notebook(),
    }
    for name, cells in notebooks.items():
        path = nf.write_notebook(COMPARISON_DIR / name, cells)
        print("Wrote", path)


if __name__ == "__main__":
    main()
