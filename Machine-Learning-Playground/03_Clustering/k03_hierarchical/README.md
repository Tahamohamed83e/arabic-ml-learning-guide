# Hierarchical Clustering — k03_hierarchical

Bilingual educational project / مشروع تعليمي ثنائي اللغة. Algorithm names, Python functions and equations stay in English; Arabic explains the reasoning.

## 1. Project Overview / نظرة عامة
Hierarchical clustering builds a tree (dendrogram) of nested groups by successive merges or splits.

التجميع الهرمي يبني شجرة (dendrogram) من مجموعات متداخلة بالدمج أو التقسيم. المشروع يطبق دورة عمل كاملة من فهم المشكلة إلى تفسير النموذج.

## 2. Learning Objectives / أهداف التعلّم
- Understand when and why `Hierarchical Clustering` is appropriate.
- Perform EDA, cleaning, preprocessing and feature engineering without leakage.
- Build and tune a scikit-learn Pipeline and interpret the result.
- فهم متى تستخدم الخوارزمية، وكيف تحمي البيانات من التسريب، وكيف تقرأ النتائج بشكل ناقد.

## 3. Dataset Source / مصدر البيانات
- Dataset / البيانات: **OpenML: banknote-authentication (v1)**
- Downloaded from / مُنزّلة من: [https://www.openml.org/d/310](https://www.openml.org/d/310)
- Rows × columns / الصفوف × الأعمدة: 1372 × 5
- Target / الهدف: Authentic/forged banknote label, used ONLY as external validation.
- Acquisition / طريقة الجلب: `openml` via an openly accessible API (no Kaggle credentials used).

**Why this dataset / لماذا هذه البيانات؟** Four continuous banknote measurements with two natural groups; dendrograms and cut-height choices are easy to inspect.

## 4. Problem Definition / تعريف المشكلة
Explore structure at multiple granularity levels without choosing K upfront.

استكشاف البنية على مستويات مختلفة دون تحديد K مسبقاً. الهدف في ملف البيانات يسمى `target` دائماً؛ في المشاريع غير المشرفة يُستخدم للتقييم الخارجي فقط.

## 5. EDA Summary / ملخص التحليل الاستكشافي
- Shape / الشكل: `[1372, 5]`
- Numerical features / خصائص رقمية: `['V1', 'V2', 'V3', 'V4']`
- Categorical features / خصائص فئوية: `[]`
- Missing values / قيم مفقودة: `none`
- Duplicate rows / صفوف مكررة: `24`
- IQR outliers / قيم شاذة حسب IQR: `{'V1': 0, 'V2': 0, 'V3': 59, 'V4': 33}`
- Target / الهدف (categorical): `1: 762, 2: 610`

Figures are in `reports/figures/` with titles, labelled axes and explanations in the notebooks. الصور تحمل عناوين ومحاور واضحة وشروحاً داخل الدفتر الأول.

## 6. Preprocessing Steps / خطوات المعالجة
- Split before fitting any transformer (stratified for classification).
- Median imputation + scaling for numeric features; mode imputation + one-hot encoding for categorical ones.
- Deterministic feature engineering only; see notebook 02 and `src/preprocessing.py`.
- التقسيم أولاً، ثم تعلم التعويض والتحجيم والترميز من بيانات التدريب فقط.

## 7. Pipeline Architecture / بنية المسار
Pipeline: `ColumnTransformer(num: SimpleImputer→Scaler, cat: OneHotEncoder)` → clustering estimator. No labels in `fit`; internal metrics select hyperparameters.

## 8. Model Training / تدريب النموذج
- `random_state=42`; cross-validation via `StratifiedKFold` (classification) or `KFold` (regression).
- Hyperparameters are tuned through the Pipeline; see `reports/training_summary.json`.

## 9. Evaluation Results / نتائج التقييم
| Metric | Value |
|---|---:|
| `Silhouette` | 0.4791 |
| `Davies_Bouldin` | 0.5095 |
| `Calinski_Harabasz` | 192.5649 |
| `n_clusters` | 2 |
| `n_noise_points` | 0 |

**Best hyperparameters / أفضل معلمات:** `{"model__n_clusters": 2, "model__linkage": "average"}`

Metrics are computed on untouched data after tuning. المقاييس محسوبة بعد الضبط على بيانات لم يُستخدم لها التدريب.
Cluster scatter and validation bars show geometry and internal quality; always inspect noise points. الرسم يوضح الشكل والمقاييس توضح الجودة الداخلية.

## 10. Key Insights / رؤى رئيسية
- Four continuous banknote measurements with two natural groups; dendrograms and cut-height choices are easy to inspect.
- No fixed K, visual hierarchy, flexible linkage.
- المعايير الجيدة لا تعني تلقائياً نموذجاً أفضل؛ راجع نوع الخطأ وتكلفته في المشكلة الحقيقية.

## 11. Limitations / القيود
- O(n²) memory, no clear objective, sensitive to noise/linkage.
- Dataset-specific limitations are documented in the source metadata.
- Cutting the dendrogram using labels; using Ward with arbitrary distance metrics.

## 12. How to Run the Project / طريقة التشغيل
```powershell
cd 03_Clustering\k03_hierarchical
python src\data_loader.py
python src\preprocessing.py
python src\train.py
python src\evaluate.py
python src\visualization.py
jupyter notebook notebooks
```

## 13. References / مراجع
- [scikit-learn Hierarchical Clustering](https://scikit-learn.org/stable/modules/clustering.html#hierarchical-clustering)
- [ISLP Ch. 12](https://www.statlearning.com/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [OpenML](https://www.openml.org/)

---

## Detailed Algorithm Education / شرح الخوارزمية بالتفصيل

1. **What is it? / ما هي؟**
   - EN: Hierarchical clustering builds a tree (dendrogram) of nested groups by successive merges or splits.
   - AR: التجميع الهرمي يبني شجرة (dendrogram) من مجموعات متداخلة بالدمج أو التقسيم.
2. **What problem does it solve? / ما المشكلة التي تحلها؟**
   - EN: Explore structure at multiple granularity levels without choosing K upfront.
   - AR: استكشاف البنية على مستويات مختلفة دون تحديد K مسبقاً.
3. **Intuition / كيف تعمل حدسياً**
   - EN: Start with every point alone, merge the closest pair, then the next, until one group remains; cut the tree where it makes sense.
   - AR: ابدأ بكل نقطة وحدها، ادمج أقرب زوج، ثم التالي، واقطع الشجرة حيث تريد.
4. **Mathematical foundation / الأساس الرياضي**
   - EN: Linkage defines inter-cluster distance: single (min), complete (max), average, Ward (variance increase).
   - AR: الـ linkage يحدد مسافة المجموعات: أصغر فاصل، أكبر فاصل، متوسط، أو Ward.
5. **Important equations / معادلات مهمة**
   - EN: Ward merges the pair minimizing the increase in within-cluster sum of squares.
   - AR: Ward يدمج الزوج الذي يقلل الزيادة في مجموع المربعات الداخلية.
6. **Important hyperparameters / معلمات مهمة**
   - EN: n_clusters, linkage, metric, distance_threshold.
   - AR: الـ linkage يؤثر كثيراً؛ Ward يعمل غالباً مع المسافة الإقليدية.
7. **How each hyperparameter affects the model / أثر كل معلمة**
   - EN: Single linkage chains; complete gives compact groups; Ward favours balanced spherical ones.
   - AR: single ينتج سلاسل، complete مجموعات مدمجة، و Ward يميل للتوازن.
8. **When to use it / متى تستخدمها**
   - EN: Small datasets, need a dendrogram and multi-level view.
   - AR: البيانات الصغيرة والحاجة لشجرة ورؤية متعددة المستويات.
9. **When to avoid it / متى تتجنبها**
   - EN: Large n (quadratic memory), heavy noise.
   - AR: العينات الكثيرة والضجيج العالي.
10. **Assumptions / الافتراضات**
   - EN: Distance/linkage reflects meaningful similarity.
   - AR: المسافة والربط يعكسان تشابهاً حقيقياً.
11. **Advantages / المزايا**
   - EN: No fixed K, visual hierarchy, flexible linkage.
   - AR: لا يحتاج K، عرض هرمي، ومرونة في الربط.
12. **Disadvantages / العيوب**
   - EN: O(n²) memory, no clear objective, sensitive to noise/linkage.
   - AR: ذاكرة O(n²)، absence of single objective، وحساسية للضجيج.
13. **Computational complexity / التعقيد الحسابي**
   - EN: O(n² log n) time and O(n²) memory for standard implementations.
   - AR: زمن O(n² log n) وذاكرة O(n²).
14. **Common mistakes / أخطاء شائعة**
   - EN: Cutting the dendrogram using labels; using Ward with arbitrary distance metrics.
   - AR: قطع الشجرة بالتسميات أو استخدام Ward مع مسافات غير مناسبة.
15. **Real-world applications / تطبيقات واقعية**
   - EN: Banknote grouping (this project), taxonomy, gene expression.
   - AR: تجميع الأوراق النقدية، التصنيف البيولوجي، وتعبير الجينات.

### Simple example / مثال بسيط

```python
from sklearn.cluster import AgglomerativeClustering
model = AgglomerativeClustering(n_clusters=2, linkage='ward')
labels = model.fit_predict(X_scaled)
```


### Python implementation in this repository / التنفيذ في هذا المستودع

```python
import sys
from pathlib import Path

repo_root = next(p for p in [Path.cwd(), *Path.cwd().parents]
                 if (p / "ml_playground" / "__init__.py").is_file())
sys.path.insert(0, str(repo_root))

from ml_playground import data, models, training

root = data.find_project_root()          # the algorithm project directory
frame = data.load_raw_dataset(root)
X_train, X_test, y_train, y_test = (
    __import__("ml_playground.preprocessing", fromlist=["load_split_files"])
    .load_split_files(root)
)
pipeline = models.build_supervised_pipeline("k03_hierarchical", X_train) \
    if "clustering" in {"regression", "classification"} \
    else models.build_unsupervised_pipeline("k03_hierarchical", frame.drop(columns=["target"]))
print(type(pipeline.named_steps["model"]).__name__)
```

### Visual explanation / شرح بصري
Cluster scatter and validation bars show geometry and internal quality; always inspect noise points. الرسم يوضح الشكل والمقاييس توضح الجودة الداخلية. Open `notebooks/01_Data_Understanding_and_EDA.ipynb` and `notebooks/04_Model_Interpretation.ipynb` for the actual figures and their interpretation.
