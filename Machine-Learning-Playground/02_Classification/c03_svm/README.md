# Support Vector Machine — c03_svm

Bilingual educational project / مشروع تعليمي ثنائي اللغة. Algorithm names, Python functions and equations stay in English; Arabic explains the reasoning.

## 1. Project Overview / نظرة عامة
SVM finds the separating hyperplane with the largest margin between classes.

SVM يبحث عن المستوى الفاصل بأكبر هامش بين الفئات. المشروع يطبق دورة عمل كاملة من فهم المشكلة إلى تفسير النموذج.

## 2. Learning Objectives / أهداف التعلّم
- Understand when and why `Support Vector Machine` is appropriate.
- Perform EDA, cleaning, preprocessing and feature engineering without leakage.
- Build and tune a scikit-learn Pipeline and interpret the result.
- فهم متى تستخدم الخوارزمية، وكيف تحمي البيانات من التسريب، وكيف تقرأ النتائج بشكل ناقد.

## 3. Dataset Source / مصدر البيانات
- Dataset / البيانات: **OpenML: wdbc (v1)**
- Downloaded from / مُنزّلة من: [https://www.openml.org/d/15](https://www.openml.org/d/15)
- Rows × columns / الصفوف × الأعمدة: 569 × 31
- Target / الهدف: Breast tumor diagnosis: malignant or benign, from digitised image features.
- Acquisition / طريقة الجلب: `openml` via an openly accessible API (no Kaggle credentials used).

**Why this dataset / لماذا هذه البيانات؟** 30 continuous features with a mostly linearly separable margin; RBF-kernel comparison shows how nonlinear boundaries can improve recall.

## 4. Problem Definition / تعريف المشكلة
Binary/multiclass classification, including nonlinear boundaries via kernels.

تصنيف ثنائي ومتعدد، وحدود غير خطية عبر الـ kernel. الهدف في ملف البيانات يسمى `target` دائماً؛ في المشاريع غير المشرفة يُستخدم للتقييم الخارجي فقط.

## 5. EDA Summary / ملخص التحليل الاستكشافي
- Shape / الشكل: `[569, 31]`
- Numerical features / خصائص رقمية: `['V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10', 'V11', 'V12', 'V13', 'V14', 'V15', 'V16', 'V17', 'V18', 'V19', 'V20', 'V21', 'V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28', 'V29', 'V30']`
- Categorical features / خصائص فئوية: `[]`
- Missing values / قيم مفقودة: `none`
- Duplicate rows / صفوف مكررة: `0`
- IQR outliers / قيم شاذة حسب IQR: `{'V1': 14, 'V2': 7, 'V3': 13, 'V4': 25, 'V5': 6, 'V6': 16, 'V7': 18, 'V8': 10, 'V9': 15, 'V10': 15, 'V11': 38, 'V12': 20, 'V13': 38, 'V14': 65, 'V15': 30, 'V16': 28, 'V17': 22, 'V18': 19, 'V19': 27, 'V20': 28, 'V21': 17, 'V22': 5, 'V23': 15, 'V24': 35, 'V25': 7, 'V26': 16, 'V27': 12, 'V28': 0, 'V29': 23, 'V30': 24}`
- Target / الهدف (categorical): `1: 357, 2: 212`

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
| `Accuracy` | 0.9649 |
| `Precision_weighted` | 0.9652 |
| `Recall_weighted` | 0.9649 |
| `F1_weighted` | 0.9647 |
| `Precision_positive` | 0.9750 |
| `Recall_positive` | 0.9286 |
| `F1_positive` | 0.9512 |
| `ROC_AUC` | 0.9934 |
| `PR_AUC` | 0.9908 |

**Best hyperparameters / أفضل معلمات:** `{"model__C": 10.0, "model__gamma": "scale", "model__kernel": "rbf"}`
**Best CV score / أفضل نتيجة تحقق متبادل:** `0.9758`

Metrics are computed on untouched data after tuning. المقاييس محسوبة بعد الضبط على بيانات لم يُستخدم لها التدريب.
The confusion matrix shows which class is confused; ROC/PR curves show threshold behaviour. المصفوفة توضح نوع الخطأ بينما المنحنيات توضح العتبة.

## 10. Key Insights / رؤى رئيسية
- 30 continuous features with a mostly linearly separable margin; RBF-kernel comparison shows how nonlinear boundaries can improve recall.
- Effective high-dimensional, memory-efficient (support vectors), kernel flexibility.
- المعايير الجيدة لا تعني تلقائياً نموذجاً أفضل؛ راجع نوع الخطأ وتكلفته في المشكلة الحقيقية.

## 11. Limitations / القيود
- Slow on large n, sensitive to C/gamma, probabilities need cross-validation fit.
- Dataset-specific limitations are documented in the source metadata.
- Skipping scaling; using RBF with default gamma blindly; comparing probability=True scores without calibration.

## 12. How to Run the Project / طريقة التشغيل
```powershell
cd 02_Classification\c03_svm
python src\data_loader.py
python src\preprocessing.py
python src\train.py
python src\evaluate.py
python src\visualization.py
jupyter notebook notebooks
```

## 13. References / مراجع
- [scikit-learn SVM](https://scikit-learn.org/stable/modules/svm.html)
- [ESL Ch. 12](https://hastie.su.domains/ElemStatLearn/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [OpenML](https://www.openml.org/)

---

## Detailed Algorithm Education / شرح الخوارزمية بالتفصيل

1. **What is it? / ما هي؟**
   - EN: SVM finds the separating hyperplane with the largest margin between classes.
   - AR: SVM يبحث عن المستوى الفاصل بأكبر هامش بين الفئات.
2. **What problem does it solve? / ما المشكلة التي تحلها؟**
   - EN: Binary/multiclass classification, including nonlinear boundaries via kernels.
   - AR: تصنيف ثنائي ومتعدد، وحدود غير خطية عبر الـ kernel.
3. **Intuition / كيف تعمل حدسياً**
   - EN: Widening the road between two classes makes future points less likely to fall on the wrong side; only support vectors define the road edges.
   - AR: توسيع الطريق بين الفئات يجعل الأخطاء أقل؛ نقاط الدعم فقط تحدد حوافه.
4. **Mathematical foundation / الأساس الرياضي**
   - EN: min ½‖w‖² + CΣξ_i subject to y_i(wᵀx_i+b) ≥ 1-ξ_i; ξ_i are slack variables.
   - AR: نقلل حجم w ونعاقب النقاط التي تخرج عن الهامش بمتغيرات ξ.
5. **Important equations / معادلات مهمة**
   - EN: Kernel trick: K(x,x') = φ(x)·φ(x'); common RBF kernel K=exp(-γ‖x-x'‖²).
   - AR: الـ kernel يحسب جداء المتجهات في فضاء ضمني دون حساب φ صراحةً.
6. **Important hyperparameters / معلمات مهمة**
   - EN: C, kernel, gamma, degree (poly).
   - AR: C يوازن الهامش مقابل الأخطاء؛ gamma يحدد مدى تأثير كل نقطة في RBF.
7. **How each hyperparameter affects the model / أثر كل معلمة**
   - EN: Large C → smaller margin, more training fit; large gamma → very wiggly boundary.
   - AR: C الكبير يضيق الهامش؛ gamma الكبير يجعل الحدود شديدة التعرج.
8. **When to use it / متى تستخدمها**
   - EN: Medium-sized tabular data with clear margins; high-dimensional text-like data.
   - AR: بيانات متوسطة بحدود واضحة أو بيانات عالية الأبعاد شبيهة بالنصوص.
9. **When to avoid it / متى تتجنبها**
   - EN: Millions of rows, heavy noise, or when you need calibrated probabilities (extra steps needed).
   - AR: الملايين من الصفوف أو الضجيج العالي أو الحاجة لاحتمالات معايرة.
10. **Assumptions / الافتراضات**
   - EN: Classes are separable with a suitable margin; scaling makes distances meaningful.
   - AR: وجود فاصل مناسب؛ التحجيم يجعل المسافة ذات معنى.
11. **Advantages / المزايا**
   - EN: Effective high-dimensional, memory-efficient (support vectors), kernel flexibility.
   - AR: فعال في الأبعاد العالية ومرن عبر الـ kernels.
12. **Disadvantages / العيوب**
   - EN: Slow on large n, sensitive to C/gamma, probabilities need cross-validation fit.
   - AR: بطيء مع كثرة العينات وحساس للمعلمات.
13. **Computational complexity / التعقيد الحسابي**
   - EN: Roughly O(n² p) to O(n³ p) training; prediction O(#support_vectors · p).
   - AR: التدريب مكلف والتنبؤ يعتمد على عدد نقاط الدعم.
14. **Common mistakes / أخطاء شائعة**
   - EN: Skipping scaling; using RBF with default gamma blindly; comparing probability=True scores without calibration.
   - AR: تجاهل التحجيم، واستخدام RBF بgamma افتراضي دون تفكير.
15. **Real-world applications / تطبيقات واقعية**
   - EN: Tumour diagnosis (this project), image classification before deep learning, text categorization.
   - AR: تشخيص الأورام، تصنيف الصور، وتصنيف النصوص.

### Simple example / مثال بسيط

```python
from sklearn.svm import SVC
svm = SVC(C=1.0, kernel='rbf', gamma='scale', probability=True)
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
pipeline = models.build_supervised_pipeline("c03_svm", X_train) \
    if "classification" in {"regression", "classification"} \
    else models.build_unsupervised_pipeline("c03_svm", frame.drop(columns=["target"]))
print(type(pipeline.named_steps["model"]).__name__)
```

### Visual explanation / شرح بصري
The confusion matrix shows which class is confused; ROC/PR curves show threshold behaviour. المصفوفة توضح نوع الخطأ بينما المنحنيات توضح العتبة. Open `notebooks/01_Data_Understanding_and_EDA.ipynb` and `notebooks/04_Model_Interpretation.ipynb` for the actual figures and their interpretation.
