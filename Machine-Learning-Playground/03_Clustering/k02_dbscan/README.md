# DBSCAN — k02_dbscan

Bilingual educational project / مشروع تعليمي ثنائي اللغة. Algorithm names, Python functions and equations stay in English; Arabic explains the reasoning.

## 1. Project Overview / نظرة عامة
DBSCAN groups together points in dense regions and marks sparse points as noise (-1).

DBSCAN يجمع النقاط في مناطق كثيفة ويسمي النقاط النادرة ضجيجاً (-1). المشروع يطبق دورة عمل كاملة من فهم المشكلة إلى تفسير النموذج.

## 2. Learning Objectives / أهداف التعلّم
- Understand when and why `DBSCAN` is appropriate.
- Perform EDA, cleaning, preprocessing and feature engineering without leakage.
- Build and tune a scikit-learn Pipeline and interpret the result.
- فهم متى تستخدم الخوارزمية، وكيف تحمي البيانات من التسريب، وكيف تقرأ النتائج بشكل ناقد.

## 3. Dataset Source / مصدر البيانات
- Dataset / البيانات: **OpenML: seeds (v1)**
- Downloaded from / مُنزّلة من: [https://www.openml.org/d/149](https://www.openml.org/d/149)
- Rows × columns / الصفوف × الأعمدة: 210 × 8
- Target / الهدف: Wheat cultivar label, used ONLY as external validation.
- Acquisition / طريقة الجلب: `openml` via an openly accessible API (no Kaggle credentials used).

**Why this dataset / لماذا هذه البيانات؟** Small, compact numerical clusters let eps/min_samples be tuned by silhouette and noise behaviour discussed explicitly.

## 4. Problem Definition / تعريف المشكلة
Clustering with arbitrary shapes and explicit noise detection.

تجميع بأشكال عشوائية وكشف صريح للضجيج. الهدف في ملف البيانات يسمى `target` دائماً؛ في المشاريع غير المشرفة يُستخدم للتقييم الخارجي فقط.

## 5. EDA Summary / ملخص التحليل الاستكشافي
- Shape / الشكل: `[210, 8]`
- Numerical features / خصائص رقمية: `['V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7']`
- Categorical features / خصائص فئوية: `[]`
- Missing values / قيم مفقودة: `none`
- Duplicate rows / صفوف مكررة: `0`
- IQR outliers / قيم شاذة حسب IQR: `{'V1': 0, 'V2': 0, 'V3': 3, 'V4': 0, 'V5': 0, 'V6': 2, 'V7': 0}`
- Target / الهدف (categorical): `1: 70, 2: 70, 3: 70`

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
| `Silhouette` | 0.2248 |
| `Davies_Bouldin` | 0.7095 |
| `Calinski_Harabasz` | 4.1607 |
| `n_clusters` | 2 |
| `n_noise_points` | 2 |

**Best hyperparameters / أفضل معلمات:** `{"model__eps": 1.0, "model__min_samples": 6}`

Metrics are computed on untouched data after tuning. المقاييس محسوبة بعد الضبط على بيانات لم يُستخدم لها التدريب.
Cluster scatter and validation bars show geometry and internal quality; always inspect noise points. الرسم يوضح الشكل والمقاييس توضح الجودة الداخلية.

## 10. Key Insights / رؤى رئيسية
- Small, compact numerical clusters let eps/min_samples be tuned by silhouette and noise behaviour discussed explicitly.
- No K required, finds shapes, labels noise.
- المعايير الجيدة لا تعني تلقائياً نموذجاً أفضل؛ راجع نوع الخطأ وتكلفته في المشكلة الحقيقية.

## 11. Limitations / القيود
- Sensitive parameters, struggles with varying density.
- Dataset-specific limitations are documented in the source metadata.
- Tuning eps on labels (leakage); ignoring the noise fraction; skipping scaling.

## 12. How to Run the Project / طريقة التشغيل
```powershell
cd 03_Clustering\k02_dbscan
python src\data_loader.py
python src\preprocessing.py
python src\train.py
python src\evaluate.py
python src\visualization.py
jupyter notebook notebooks
```

## 13. References / مراجع
- [scikit-learn DBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html)
- [Original DBSCAN paper](https://www.aaai.org/Papers/KDD/1996/KDD96-037.pdf)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [OpenML](https://www.openml.org/)

---

## Detailed Algorithm Education / شرح الخوارزمية بالتفصيل

1. **What is it? / ما هي؟**
   - EN: DBSCAN groups together points in dense regions and marks sparse points as noise (-1).
   - AR: DBSCAN يجمع النقاط في مناطق كثيفة ويسمي النقاط النادرة ضجيجاً (-1).
2. **What problem does it solve? / ما المشكلة التي تحلها؟**
   - EN: Clustering with arbitrary shapes and explicit noise detection.
   - AR: تجميع بأشكال عشوائية وكشف صريح للضجيج.
3. **Intuition / كيف تعمل حدسياً**
   - EN: A point is core if enough neighbours live within eps; reachable points join its cluster, isolated points stay noise.
   - AR: النقطة «جوهرية» إذا كان لها جيران كافيون ضمن eps؛ المعزولة تبقى ضجيجاً.
4. **Mathematical foundation / الأساس الرياضي**
   - EN: eps = neighbourhood radius; min_samples = density threshold; connectivity chains merge clusters.
   - AR: eps نصف قطر الجوار، و min_samples عتبة الكثافة، والاتصال يدمج المجموعات.
5. **Important equations / معادلات مهمة**
   - EN: Core point: |N_eps(x)| ≥ min_samples; noise = not reachable from any core point.
   - AR: النقطة الجوهرية لديها جيران كافيون؛ والضجيج لا يمكن الوصول إليه من أي جوهر.
6. **Important hyperparameters / معلمات مهمة**
   - EN: eps, min_samples, metric.
   - AR: eps يحدد حجم الجوار و min_samples حساسية الكثافة.
7. **How each hyperparameter affects the model / أثر كل معلمة**
   - EN: Tiny eps → all noise; huge eps → one cluster; larger min_samples → more noise.
   - AR: eps الصغير يجعل كل شيء ضجيجاً والكبير يدمج الكل في مجموعة واحدة.
8. **When to use it / متى تستخدمها**
   - EN: Spatial data, irregular shapes, outlier detection needed.
   - AR: البيانات المكانية والأشكال غير المنتظمة والحاجة لكشف الشذوذ.
9. **When to avoid it / متى تتجنبها**
   - EN: Clusters with very different densities, high-dimensional data without distance engineering.
   - AR: مجموعات بكثافات مختلفة جداً أو أبعاد عالية دون هندسة مسافة.
10. **Assumptions / الافتراضات**
   - EN: Density defines clusters; distances are meaningful after scaling.
   - AR: الكثافة هي معيار المجموعة والمسافات ذات معنى بعد التحجيم.
11. **Advantages / المزايا**
   - EN: No K required, finds shapes, labels noise.
   - AR: لا يحتاج K، يكتشف الأشكال، ويعلّم الضجيج.
12. **Disadvantages / العيوب**
   - EN: Sensitive parameters, struggles with varying density.
   - AR: حساس للمعلمات وضعيف مع تباين الكثافة.
13. **Computational complexity / التعقيد الحسابي**
   - EN: O(n log n) with spatial index, O(n²) without.
   - AR: من O(n log n) إلى O(n²) حسب الفهرسة.
14. **Common mistakes / أخطاء شائعة**
   - EN: Tuning eps on labels (leakage); ignoring the noise fraction; skipping scaling.
   - AR: ضبط eps بالتسميات، تجاهل نسبة الضجيج، وتجاهل التحجيم.
15. **Real-world applications / تطبيقات واقعية**
   - EN: Wheat kernel grouping (this project), GPS clusters, anomaly detection.
   - AR: تجميع حبوب القمح، تجمعات GPS، وكشف الشذوذ.

### Simple example / مثال بسيط

```python
from sklearn.cluster import DBSCAN
db = DBSCAN(eps=0.6, min_samples=6).fit(X_scaled)
n_noise = (db.labels_ == -1).sum()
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
pipeline = models.build_supervised_pipeline("k02_dbscan", X_train) \
    if "clustering" in {"regression", "classification"} \
    else models.build_unsupervised_pipeline("k02_dbscan", frame.drop(columns=["target"]))
print(type(pipeline.named_steps["model"]).__name__)
```

### Visual explanation / شرح بصري
Cluster scatter and validation bars show geometry and internal quality; always inspect noise points. الرسم يوضح الشكل والمقاييس توضح الجودة الداخلية. Open `notebooks/01_Data_Understanding_and_EDA.ipynb` and `notebooks/04_Model_Interpretation.ipynb` for the actual figures and their interpretation.
