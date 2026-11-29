# K-Means — k01_kmeans

Bilingual educational project / مشروع تعليمي ثنائي اللغة. Algorithm names, Python functions and equations stay in English; Arabic explains the reasoning.

## 1. Project Overview / نظرة عامة
K-Means partitions data into K clusters by alternating centroid assignment and centroid updates.

K-Means يقسم البيانات إلى K مجموعات بالتناوب بين تعيين النقاط وتحديث المراكز. المشروع يطبق دورة عمل كاملة من فهم المشكلة إلى تفسير النموذج.

## 2. Learning Objectives / أهداف التعلّم
- Understand when and why `K-Means` is appropriate.
- Perform EDA, cleaning, preprocessing and feature engineering without leakage.
- Build and tune a scikit-learn Pipeline and interpret the result.
- فهم متى تستخدم الخوارزمية، وكيف تحمي البيانات من التسريب، وكيف تقرأ النتائج بشكل ناقد.

## 3. Dataset Source / مصدر البيانات
- Dataset / البيانات: **scikit-learn: load_wine**
- Downloaded from / مُنزّلة من: [https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html)
- Rows × columns / الصفوف × الأعمدة: 178 × 14
- Target / الهدف: Cultivar label, used ONLY as external validation, never during fitting.
- Acquisition / طريقة الجلب: `sklearn` via an openly accessible API (no Kaggle credentials used).

**Why this dataset / لماذا هذه البيانات؟** Three wine cultivars with 13 continuous chemical measurements; the true grouping provides an honest check of unsupervised structure.

## 4. Problem Definition / تعريف المشكلة
Discover groups when the number of groups is chosen in advance.

اكتشاف المجموعات عند معرفة عددها مسبقاً. الهدف في ملف البيانات يسمى `target` دائماً؛ في المشاريع غير المشرفة يُستخدم للتقييم الخارجي فقط.

## 5. EDA Summary / ملخص التحليل الاستكشافي
- Shape / الشكل: `[178, 14]`
- Numerical features / خصائص رقمية: `['alcohol', 'malic_acid', 'ash', 'alcalinity_of_ash', 'magnesium', 'total_phenols', 'flavanoids', 'nonflavanoid_phenols', 'proanthocyanins', 'color_intensity', 'hue', 'od280/od315_of_diluted_wines', 'proline']`
- Categorical features / خصائص فئوية: `[]`
- Missing values / قيم مفقودة: `none`
- Duplicate rows / صفوف مكررة: `0`
- IQR outliers / قيم شاذة حسب IQR: `{'alcohol': 0, 'malic_acid': 3, 'ash': 3, 'alcalinity_of_ash': 4, 'magnesium': 4, 'total_phenols': 0, 'flavanoids': 0, 'nonflavanoid_phenols': 0, 'proanthocyanins': 2, 'color_intensity': 4, 'hue': 1, 'od280/od315_of_diluted_wines': 0, 'proline': 0}`
- Target / الهدف (categorical): `1: 71, 0: 59, 2: 48`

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
| `Silhouette` | 0.2849 |
| `Davies_Bouldin` | 1.3892 |
| `Calinski_Harabasz` | 70.9400 |
| `n_clusters` | 3 |
| `n_noise_points` | 0 |

**Best hyperparameters / أفضل معلمات:** `{"model__n_clusters": 3}`

Metrics are computed on untouched data after tuning. المقاييس محسوبة بعد الضبط على بيانات لم يُستخدم لها التدريب.
Cluster scatter and validation bars show geometry and internal quality; always inspect noise points. الرسم يوضح الشكل والمقاييس توضح الجودة الداخلية.

## 10. Key Insights / رؤى رئيسية
- Three wine cultivars with 13 continuous chemical measurements; the true grouping provides an honest check of unsupervised structure.
- Fast, simple, scales to large datasets.
- المعايير الجيدة لا تعني تلقائياً نموذجاً أفضل؛ راجع نوع الخطأ وتكلفته في المشكلة الحقيقية.

## 11. Limitations / القيود
- Needs K, sensitive to initialization/scaling/outliers, spherical bias.
- Dataset-specific limitations are documented in the source metadata.
- Skipping scaling; choosing K by eyeballing a 2D plot only; using labels during fit.

## 12. How to Run the Project / طريقة التشغيل
```powershell
cd 03_Clustering\k01_kmeans
python src\data_loader.py
python src\preprocessing.py
python src\train.py
python src\evaluate.py
python src\visualization.py
jupyter notebook notebooks
```

## 13. References / مراجع
- [scikit-learn KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
- [ESL Ch. 14](https://hastie.su.domains/ElemStatLearn/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [OpenML](https://www.openml.org/)

---

## Detailed Algorithm Education / شرح الخوارزمية بالتفصيل

1. **What is it? / ما هي؟**
   - EN: K-Means partitions data into K clusters by alternating centroid assignment and centroid updates.
   - AR: K-Means يقسم البيانات إلى K مجموعات بالتناوب بين تعيين النقاط وتحديث المراكز.
2. **What problem does it solve? / ما المشكلة التي تحلها؟**
   - EN: Discover groups when the number of groups is chosen in advance.
   - AR: اكتشاف المجموعات عند معرفة عددها مسبقاً.
3. **Intuition / كيف تعمل حدسياً**
   - EN: Place K pins, assign each point to its nearest pin, move pins to their points' centre, repeat until stable.
   - AR: ضع K دبابيس، انسُب كل نقطة لأقرب دبوس، ثم انقل الدبابيس إلى مركز نقاطها.
4. **Mathematical foundation / الأساس الرياضي**
   - EN: Minimize within-cluster sum of squares: Σ_k Σ_{x∈C_k} ‖x-μ_k‖².
   - AR: نقلل مجموع المربعات داخل المجموعات.
5. **Important equations / معادلات مهمة**
   - EN: Assignment c_i = argmin_k ‖x_i-μ_k‖²; update μ_k = mean(x_i ∈ C_k).
   - AR: التعيين لأقرب مركز، ثم التحديث إلى متوسط النقاط.
6. **Important hyperparameters / معلمات مهمة**
   - EN: n_clusters (K), init, n_init, max_iter.
   - AR: K أهم معلمة؛ n_init يكرر التهيئة لتجنب الحلول السيئة.
7. **How each hyperparameter affects the model / أثر كل معلمة**
   - EN: Wrong K forces artificial splits; more n_init improves stability at higher cost.
   - AR: K الخاطئ يفرض تقسيماً صناعياً؛ تكرار التهيئة يحسن الاستقرار.
8. **When to use it / متى تستخدمها**
   - EN: Compact, roughly spherical clusters; segmentation with a business-chosen K.
   - AR: مجموعات مدمجة شبه كروية وتجزئة يحددها العمل.
9. **When to avoid it / متى تتجنبها**
   - EN: Irregular shapes, very different cluster sizes, many outliers.
   - AR: الأشكال غير المنتظمة والأحجام المختلفة جداً والقيم الشاذة.
10. **Assumptions / الافتراضات**
   - EN: Euclidean distance is meaningful; clusters have comparable variance.
   - AR: المسافة الإقليدية ذات معنى وتباين المجموعات متقارب.
11. **Advantages / المزايا**
   - EN: Fast, simple, scales to large datasets.
   - AR: سريع وبسيط وقابل للتوسع.
12. **Disadvantages / العيوب**
   - EN: Needs K, sensitive to initialization/scaling/outliers, spherical bias.
   - AR: يحتاج K ويتأثر بالتهيئة والحجم والشذوذ.
13. **Computational complexity / التعقيد الحسابي**
   - EN: O(n K d · iterations).
   - AR: خطي في عدد العينات والمجموعات والأبعاد لكل تكرار.
14. **Common mistakes / أخطاء شائعة**
   - EN: Skipping scaling; choosing K by eyeballing a 2D plot only; using labels during fit.
   - AR: تجاهل التحجيم، اختيار K بالنظر فقط، أو إدخال التسميات أثناء التدريب.
15. **Real-world applications / تطبيقات واقعية**
   - EN: Customer segmentation, wine cultivar grouping (this project).
   - AR: تجزئة العملاء وتجميع أصناف النبيذ.

### Simple example / مثال بسيط

```python
from sklearn.cluster import KMeans
km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X_scaled)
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
pipeline = models.build_supervised_pipeline("k01_kmeans", X_train) \
    if "clustering" in {"regression", "classification"} \
    else models.build_unsupervised_pipeline("k01_kmeans", frame.drop(columns=["target"]))
print(type(pipeline.named_steps["model"]).__name__)
```

### Visual explanation / شرح بصري
Cluster scatter and validation bars show geometry and internal quality; always inspect noise points. الرسم يوضح الشكل والمقاييس توضح الجودة الداخلية. Open `notebooks/01_Data_Understanding_and_EDA.ipynb` and `notebooks/04_Model_Interpretation.ipynb` for the actual figures and their interpretation.
