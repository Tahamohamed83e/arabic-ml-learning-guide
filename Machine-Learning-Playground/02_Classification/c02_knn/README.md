# K-Nearest Neighbors — c02_knn

Bilingual educational project / مشروع تعليمي ثنائي اللغة. Algorithm names, Python functions and equations stay in English; Arabic explains the reasoning.

## 1. Project Overview / نظرة عامة
K-Nearest Neighbors classifies a point by the majority label of its k closest training points.

KNN يصنّف النقطة بأغلبية تسميات أقرب k نقاط في التدريب. المشروع يطبق دورة عمل كاملة من فهم المشكلة إلى تفسير النموذج.

## 2. Learning Objectives / أهداف التعلّم
- Understand when and why `K-Nearest Neighbors` is appropriate.
- Perform EDA, cleaning, preprocessing and feature engineering without leakage.
- Build and tune a scikit-learn Pipeline and interpret the result.
- فهم متى تستخدم الخوارزمية، وكيف تحمي البيانات من التسريب، وكيف تقرأ النتائج بشكل ناقد.

## 3. Dataset Source / مصدر البيانات
- Dataset / البيانات: **scikit-learn: load_iris**
- Downloaded from / مُنزّلة من: [https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html)
- Rows × columns / الصفوف × الأعمدة: 150 × 5
- Target / الهدف: Iris species: setosa, versicolor or virginica.
- Acquisition / طريقة الجلب: `sklearn` via an openly accessible API (no Kaggle credentials used).

**Why this dataset / لماذا هذه البيانات؟** Four interpretable measurements and three well-separated classes make the distance-based decision boundary and the effect of K easy to see.

## 4. Problem Definition / تعريف المشكلة
Classification when local similarity is meaningful and no explicit model is wanted.

تصنيف يعتمد التشابه المحلي دون بناء معادلة صريحة. الهدف في ملف البيانات يسمى `target` دائماً؛ في المشاريع غير المشرفة يُستخدم للتقييم الخارجي فقط.

## 5. EDA Summary / ملخص التحليل الاستكشافي
- Shape / الشكل: `[150, 5]`
- Numerical features / خصائص رقمية: `['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']`
- Categorical features / خصائص فئوية: `[]`
- Missing values / قيم مفقودة: `none`
- Duplicate rows / صفوف مكررة: `1`
- IQR outliers / قيم شاذة حسب IQR: `{'sepal length (cm)': 0, 'sepal width (cm)': 4, 'petal length (cm)': 0, 'petal width (cm)': 0}`
- Target / الهدف (categorical): `0: 50, 1: 50, 2: 50`

Figures are in `reports/figures/` with titles, labelled axes and explanations in the notebooks. الصور تحمل عناوين ومحاور واضحة وشروحاً داخل الدفتر الأول.

## 6. Preprocessing Steps / خطوات المعالجة
- Split before fitting any transformer (stratified for classification).
- Median imputation + scaling for numeric features; mode imputation + one-hot encoding for categorical ones.
- Deterministic feature engineering only; see notebook 02 and `src/preprocessing.py`.
- التقسيم أولاً، ثم تعلم التعويض والتحجيم والترميز من بيانات التدريب فقط.

## 7. Pipeline Architecture / بنية المسار
Pipeline: `ColumnTransformer(num: SimpleImputer→Scaler, cat: SimpleImputer→OneHotEncoder)` → classifier. Stratified split and StratifiedKFold CV.

## 8. Model Training / تدريب النموذج
- `random_state=42`; cross-validation via `StratifiedKFold` (classification) or `KFold` (regression).
- Hyperparameters are tuned through the Pipeline; see `reports/training_summary.json`.

## 9. Evaluation Results / نتائج التقييم
| Metric | Value |
|---|---:|
| `Accuracy` | 0.9333 |
| `Precision_weighted` | 0.9444 |
| `Recall_weighted` | 0.9333 |
| `F1_weighted` | 0.9327 |
| `ROC_AUC_OVR_weighted` | 0.9933 |
| `PR_AUC_macro` | 0.9778 |

**Best hyperparameters / أفضل معلمات:** `{"model__n_neighbors": 3, "model__weights": "uniform"}`
**Best CV score / أفضل نتيجة تحقق متبادل:** `0.9665`

Metrics are computed on untouched data after tuning. المقاييس محسوبة بعد الضبط على بيانات لم يُستخدم لها التدريب.
The confusion matrix shows which class is confused; ROC/PR curves show threshold behaviour. المصفوفة توضح نوع الخطأ بينما المنحنيات توضح العتبة.

## 10. Key Insights / رؤى رئيسية
- Four interpretable measurements and three well-separated classes make the distance-based decision boundary and the effect of K easy to see.
- No training phase; adapts to local structure; simple.
- المعايير الجيدة لا تعني تلقائياً نموذجاً أفضل؛ راجع نوع الخطأ وتكلفته في المشكلة الحقيقية.

## 11. Limitations / القيود
- Slow prediction, storage-heavy, curse of dimensionality.
- Dataset-specific limitations are documented in the source metadata.
- Forgetting scaling; choosing k on the test set; using unweighted voting with imbalance.

## 12. How to Run the Project / طريقة التشغيل
```powershell
cd 02_Classification\c02_knn
python src\data_loader.py
python src\preprocessing.py
python src\train.py
python src\evaluate.py
python src\visualization.py
jupyter notebook notebooks
```

## 13. References / مراجع
- [scikit-learn KNN](https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)
- [ESL Ch. 13](https://hastie.su.domains/ElemStatLearn/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [OpenML](https://www.openml.org/)

---

## Detailed Algorithm Education / شرح الخوارزمية بالتفصيل

1. **What is it? / ما هي؟**
   - EN: K-Nearest Neighbors classifies a point by the majority label of its k closest training points.
   - AR: KNN يصنّف النقطة بأغلبية تسميات أقرب k نقاط في التدريب.
2. **What problem does it solve? / ما المشكلة التي تحلها؟**
   - EN: Classification when local similarity is meaningful and no explicit model is wanted.
   - AR: تصنيف يعتمد التشابه المحلي دون بناء معادلة صريحة.
3. **Intuition / كيف تعمل حدسياً**
   - EN: Tell me who your neighbours are and I'll tell you who you are; distance defines 'neighbour'.
   - AR: قل لي من جيرانك فأقول لك من أنت؛ المسافة هي المعيار.
4. **Mathematical foundation / الأساس الرياضي**
   - EN: ŷ = argmax_c Σ_{i∈N_k(x)} 1[y_i=c], with Euclidean distance by default.
   - AR: التصويت الأكبر بين الجيران؛ المسافة الإقليدية هي الافتراض.
5. **Important equations / معادلات مهمة**
   - EN: d(x,x_i)=√Σⱼ(xⱼ-x_{ij})²; distance weighting can use w_i=1/d_i.
   - AR: المسافة الإقليدية؛ يمكن ترجيح الجيران الأقرب بـ 1/d.
6. **Important hyperparameters / معلمات مهمة**
   - EN: n_neighbors (k), weights, metric, p.
   - AR: k أهم معلمة؛ weights='distance' يجعل الجريب القريب أقوى.
7. **How each hyperparameter affects the model / أثر كل معلمة**
   - EN: Small k → noisy boundary; large k → oversmoothing; odd k reduces ties in binary problems.
   - AR: k الصغير حدّه ضجيجي والكبير يمحو التفاصيل.
8. **When to use it / متى تستخدمها**
   - EN: Small clean datasets, nonstandard boundaries, interpretable local examples.
   - AR: بيانات صغيرة ونظيفة وحدود غير مألوفة.
9. **When to avoid it / متى تتجنبها**
   - EN: High-dimensional features, large test sets, strong class imbalance.
   - AR: الأبعاد العالية ومجموعات الاختبار الكبيرة وعدم توازن الفئات.
10. **Assumptions / الافتراضات**
   - EN: Similar feature vectors imply similar labels; features are on comparable scales.
   - AR: التشابه في الخصائص يعني تشابهاً في التسمية، والخصائص متقاربة الحجم.
11. **Advantages / المزايا**
   - EN: No training phase; adapts to local structure; simple.
   - AR: لا يحتاج تدريباً ويتكيف مع البنية المحلية.
12. **Disadvantages / العيوب**
   - EN: Slow prediction, storage-heavy, curse of dimensionality.
   - AR: تنبؤ بطيء، تخزين كبير، وتأثر بالأبعاد العالية.
13. **Computational complexity / التعقيد الحسابي**
   - EN: Training O(1); prediction O(n d) per sample with brute force.
   - AR: التدريب شبه مجاني والتنبؤ مكلف لكل عينة.
14. **Common mistakes / أخطاء شائعة**
   - EN: Forgetting scaling; choosing k on the test set; using unweighted voting with imbalance.
   - AR: نسيان التحجيم أو اختيار k من الاختبار أو تجاهل عدم التوازن.
15. **Real-world applications / تطبيقات واقعية**
   - EN: Iris species (this project), recommendation by similar users, anomaly flags.
   - AR: أنواع السوسن، التوصية بالمستخدمين المتشابهين، وكشف الشذوذ.

### Simple example / مثال بسيط

```python
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=5, weights='distance')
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
pipeline = models.build_supervised_pipeline("c02_knn", X_train) \
    if "classification" in {"regression", "classification"} \
    else models.build_unsupervised_pipeline("c02_knn", frame.drop(columns=["target"]))
print(type(pipeline.named_steps["model"]).__name__)
```

### Visual explanation / شرح بصري
The confusion matrix shows which class is confused; ROC/PR curves show threshold behaviour. المصفوفة توضح نوع الخطأ بينما المنحنيات توضح العتبة. Open `notebooks/01_Data_Understanding_and_EDA.ipynb` and `notebooks/04_Model_Interpretation.ipynb` for the actual figures and their interpretation.
