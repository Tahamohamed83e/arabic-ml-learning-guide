# PCA — d01_pca

Bilingual educational project / مشروع تعليمي ثنائي اللغة. Algorithm names, Python functions and equations stay in English; Arabic explains the reasoning.

## 1. Project Overview / نظرة عامة
PCA finds orthogonal directions of maximum variance and projects data onto the top ones.

PCA يجد اتجاهات متعامدة بأقصى تباين ويسقط البيانات عليها. المشروع يطبق دورة عمل كاملة من فهم المشكلة إلى تفسير النموذج.

## 2. Learning Objectives / أهداف التعلّم
- Understand when and why `PCA` is appropriate.
- Perform EDA, cleaning, preprocessing and feature engineering without leakage.
- Build and tune a scikit-learn Pipeline and interpret the result.
- فهم متى تستخدم الخوارزمية، وكيف تحمي البيانات من التسريب، وكيف تقرأ النتائج بشكل ناقد.

## 3. Dataset Source / مصدر البيانات
- Dataset / البيانات: **scikit-learn: load_digits**
- Downloaded from / مُنزّلة من: [https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
- Rows × columns / الصفوف × الأعمدة: 1797 × 65
- Target / الهدف: Digit class (0-9), used for visualisation/neighbourhood assessment only.
- Acquisition / طريقة الجلب: `sklearn` via an openly accessible API (no Kaggle credentials used).

**Why this dataset / لماذا هذه البيانات؟** 64 pixel features contain correlated structure; explained variance and 2D projections are directly interpretable.

## 4. Problem Definition / تعريف المشكلة
Compress correlated features, denoise, and visualize high-dimensional data.

ضغط الخصائص المترابطة وتقليل الضجيج والتصور. الهدف في ملف البيانات يسمى `target` دائماً؛ في المشاريع غير المشرفة يُستخدم للتقييم الخارجي فقط.

## 5. EDA Summary / ملخص التحليل الاستكشافي
- Shape / الشكل: `[1797, 65]`
- Numerical features / خصائص رقمية: `['pixel_0_0', 'pixel_0_1', 'pixel_0_2', 'pixel_0_3', 'pixel_0_4', 'pixel_0_5', 'pixel_0_6', 'pixel_0_7', 'pixel_1_0', 'pixel_1_1', 'pixel_1_2', 'pixel_1_3', 'pixel_1_4', 'pixel_1_5', 'pixel_1_6', 'pixel_1_7', 'pixel_2_0', 'pixel_2_1', 'pixel_2_2', 'pixel_2_3', 'pixel_2_4', 'pixel_2_5', 'pixel_2_6', 'pixel_2_7', 'pixel_3_0', 'pixel_3_1', 'pixel_3_2', 'pixel_3_3', 'pixel_3_4', 'pixel_3_5', 'pixel_3_6', 'pixel_3_7', 'pixel_4_0', 'pixel_4_1', 'pixel_4_2', 'pixel_4_3', 'pixel_4_4', 'pixel_4_5', 'pixel_4_6', 'pixel_4_7', 'pixel_5_0', 'pixel_5_1', 'pixel_5_2', 'pixel_5_3', 'pixel_5_4', 'pixel_5_5', 'pixel_5_6', 'pixel_5_7', 'pixel_6_0', 'pixel_6_1', 'pixel_6_2', 'pixel_6_3', 'pixel_6_4', 'pixel_6_5', 'pixel_6_6', 'pixel_6_7', 'pixel_7_0', 'pixel_7_1', 'pixel_7_2', 'pixel_7_3', 'pixel_7_4', 'pixel_7_5', 'pixel_7_6', 'pixel_7_7']`
- Categorical features / خصائص فئوية: `[]`
- Missing values / قيم مفقودة: `none`
- Duplicate rows / صفوف مكررة: `0`
- IQR outliers / قيم شاذة حسب IQR: `{'pixel_0_0': 0, 'pixel_0_1': 266, 'pixel_0_2': 0, 'pixel_0_3': 112, 'pixel_0_4': 100, 'pixel_0_5': 0, 'pixel_0_6': 428, 'pixel_0_7': 48, 'pixel_1_0': 7, 'pixel_1_1': 156, 'pixel_1_2': 0, 'pixel_1_3': 0, 'pixel_1_4': 0, 'pixel_1_5': 0, 'pixel_1_6': 237, 'pixel_1_7': 49, 'pixel_2_0': 4, 'pixel_2_1': 89, 'pixel_2_2': 0, 'pixel_2_3': 0, 'pixel_2_4': 0, 'pixel_2_5': 0, 'pixel_2_6': 128, 'pixel_2_7': 33, 'pixel_3_0': 2, 'pixel_3_1': 37, 'pixel_3_2': 0, 'pixel_3_3': 0, 'pixel_3_4': 0, 'pixel_3_5': 0, 'pixel_3_6': 79, 'pixel_3_7': 4, 'pixel_4_0': 0, 'pixel_4_1': 66, 'pixel_4_2': 0, 'pixel_4_3': 0, 'pixel_4_4': 0, 'pixel_4_5': 0, 'pixel_4_6': 0, 'pixel_4_7': 0, 'pixel_5_0': 9, 'pixel_5_1': 181, 'pixel_5_2': 0, 'pixel_5_3': 0, 'pixel_5_4': 0, 'pixel_5_5': 0, 'pixel_5_6': 0, 'pixel_5_7': 22, 'pixel_6_0': 4, 'pixel_6_1': 421, 'pixel_6_2': 0, 'pixel_6_3': 0, 'pixel_6_4': 0, 'pixel_6_5': 0, 'pixel_6_6': 0, 'pixel_6_7': 116, 'pixel_7_0': 1, 'pixel_7_1': 219, 'pixel_7_2': 0, 'pixel_7_3': 144, 'pixel_7_4': 114, 'pixel_7_5': 0, 'pixel_7_6': 267, 'pixel_7_7': 110}`
- Target / الهدف (categorical): `3: 183, 1: 182, 5: 182, 4: 181, 6: 181, 9: 180`

Figures are in `reports/figures/` with titles, labelled axes and explanations in the notebooks. الصور تحمل عناوين ومحاور واضحة وشروحاً داخل الدفتر الأول.

## 6. Preprocessing Steps / خطوات المعالجة
- Split before fitting any transformer (stratified for classification).
- Median imputation + scaling for numeric features; mode imputation + one-hot encoding for categorical ones.
- Deterministic feature engineering only; see notebook 02 and `src/preprocessing.py`.
- التقسيم أولاً، ثم تعلم التعويض والتحجيم والترميز من بيانات التدريب فقط.

## 7. Pipeline Architecture / بنية المسار
Pipeline: `preprocessor → transformer`. No labels in `fit`; explained variance / trustworthiness select and assess the embedding.

## 8. Model Training / تدريب النموذج
- `random_state=42`; cross-validation via `StratifiedKFold` (classification) or `KFold` (regression).
- Hyperparameters are tuned through the Pipeline; see `reports/training_summary.json`.

## 9. Evaluation Results / نتائج التقييم
| Metric | Value |
|---|---:|
| `Trustworthiness_10` | 0.9915 |
| `original_dimensions` | 64 |
| `embedding_dimensions` | 10 |
| `Cumulative_Explained_Variance` | 0.5887 |
| `Neighbor_Label_Agreement` | 0.8871 |

**Best hyperparameters / أفضل معلمات:** `{"model__n_components": 10}`

Metrics are computed on untouched data after tuning. المقاييس محسوبة بعد الضبط على بيانات لم يُستخدم لها التدريب.
The 2D plot is qualitative; trustworthiness and explained variance are the numerical checks. الرسم نوعي والمقاييس الرقمية هي الدليل.

## 10. Key Insights / رؤى رئيسية
- 64 pixel features contain correlated structure; explained variance and 2D projections are directly interpretable.
- Fast, deterministic, reversible projection, explained variance.
- المعايير الجيدة لا تعني تلقائياً نموذجاً أفضل؛ راجع نوع الخطأ وتكلفته في المشكلة الحقيقية.

## 11. Limitations / القيود
- Linear only; unsupervised components may ignore class-discriminative directions.
- Dataset-specific limitations are documented in the source metadata.
- Interpreting 2D PCA as ground truth; fitting PCA before splitting in supervised workflows.

## 12. How to Run the Project / طريقة التشغيل
```powershell
cd 04_Dimensionality_Reduction\d01_pca
python src\data_loader.py
python src\preprocessing.py
python src\train.py
python src\evaluate.py
python src\visualization.py
jupyter notebook notebooks
```

## 13. References / مراجع
- [scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
- [ESL Ch. 14](https://hastie.su.domains/ElemStatLearn/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [OpenML](https://www.openml.org/)

---

## Detailed Algorithm Education / شرح الخوارزمية بالتفصيل

1. **What is it? / ما هي؟**
   - EN: PCA finds orthogonal directions of maximum variance and projects data onto the top ones.
   - AR: PCA يجد اتجاهات متعامدة بأقصى تباين ويسقط البيانات عليها.
2. **What problem does it solve? / ما المشكلة التي تحلها؟**
   - EN: Compress correlated features, denoise, and visualize high-dimensional data.
   - AR: ضغط الخصائص المترابطة وتقليل الضجيج والتصور.
3. **Intuition / كيف تعمل حدسياً**
   - EN: Rotate the data cloud so that the longest axis comes first; keeping the first axes preserves most spread.
   - AR: ندوّر سحابة البيانات حتى يصبح أطول محور أولاً، فنحتفظ بمعظم الانتشار.
4. **Mathematical foundation / الأساس الرياضي**
   - EN: Solve Cov(X)v = λv; eigenvectors are principal directions, eigenvalues are variances.
   - AR: المتجهات الذاتية لمصفوفة التغاير هي الاتجاهات، والقيم الذاتية هي التباينات.
5. **Important equations / معادلات مهمة**
   - EN: Explained variance ratio = λ_k / Σλ_j; reconstruction = Z_k V_kᵀ.
   - AR: نسبة التباين المفسّر = λ_k / المجموع؛ إعادة البناء = Z_k V_kᵀ.
6. **Important hyperparameters / معلمات مهمة**
   - EN: n_components, svd_solver, whiten.
   - AR: عدد المكونات يحدد مقدار التباين المحتفظ به.
7. **How each hyperparameter affects the model / أثر كل معلمة**
   - EN: More components → more variance retained but less compression; whiten removes variance scaling.
   - AR: المكونات الأكثر تحتفظ بتباين أكثر وتقلل الضغط.
8. **When to use it / متى تستخدمها**
   - EN: Preprocessing for noisy high-dimensional data, visualization when structure is roughly linear.
   - AR: معالجة أولية للبيانات عالية الأبعاد والتصور cuando البنية خطية تقريباً.
9. **When to avoid it / متى تتجنبها**
   - EN: Nonlinear manifolds; when components must be semantically meaningful without rotation.
   - AR: ال manifolds غير الخطية أو عندما يجب أن تكون المكونات ذات معنى مباشر.
10. **Assumptions / الافتراضات**
   - EN: Variance captures information; features are centered and scaled.
   - AR: التباين يمثل المعلومة، والخصائص مُمركزة ومحجّمة.
11. **Advantages / المزايا**
   - EN: Fast, deterministic, reversible projection, explained variance.
   - AR: سريع، ثابت، قابل للعكس تقريباً، ويعطي نسبة التباين.
12. **Disadvantages / العيوب**
   - EN: Linear only; unsupervised components may ignore class-discriminative directions.
   - AR: خطي فقط، وقد يتجاهل اتجاهات تهم التصنيف.
13. **Computational complexity / التعقيد الحسابي**
   - EN: O(min(n p², n² p)) via SVD.
   - AR: عبر SVD بترتيب مضاعفات الأبعاد.
14. **Common mistakes / أخطاء شائعة**
   - EN: Interpreting 2D PCA as ground truth; fitting PCA before splitting in supervised workflows.
   - AR: اعتبار رسم PCA حقيقة، أو تطبيق PCA قبل التقسيم في المسارات المشرفة.
15. **Real-world applications / تطبيقات واقعية**
   - EN: Digit compression (this project), face eigenfaces, feature decorrelation.
   - AR: ضغط أرقام الخط، الوجوه، وإزالة الارتباط بين الخصائص.

### Simple example / مثال بسيط

```python
from sklearn.decomposition import PCA
pca = PCA(n_components=2, random_state=42)
Z = pca.fit_transform(X_scaled)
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
pipeline = models.build_supervised_pipeline("d01_pca", X_train) \
    if "dimensionality_reduction" in {"regression", "classification"} \
    else models.build_unsupervised_pipeline("d01_pca", frame.drop(columns=["target"]))
print(type(pipeline.named_steps["model"]).__name__)
```

### Visual explanation / شرح بصري
The 2D plot is qualitative; trustworthiness and explained variance are the numerical checks. الرسم نوعي والمقاييس الرقمية هي الدليل. Open `notebooks/01_Data_Understanding_and_EDA.ipynb` and `notebooks/04_Model_Interpretation.ipynb` for the actual figures and their interpretation.
