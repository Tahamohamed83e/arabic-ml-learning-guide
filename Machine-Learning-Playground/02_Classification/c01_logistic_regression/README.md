# Logistic Regression — c01_logistic_regression

Bilingual educational project / مشروع تعليمي ثنائي اللغة. Algorithm names, Python functions and equations stay in English; Arabic explains the reasoning.

## 1. Project Overview / نظرة عامة
Logistic Regression models P(y=1|x) with a linear score passed through the sigmoid function.

انحدار لوجستي يحسب احتمال الفئة بعد تمرير درجة خطية عبر sigmoid. المشروع يطبق دورة عمل كاملة من فهم المشكلة إلى تفسير النموذج.

## 2. Learning Objectives / أهداف التعلّم
- Understand when and why `Logistic Regression` is appropriate.
- Perform EDA, cleaning, preprocessing and feature engineering without leakage.
- Build and tune a scikit-learn Pipeline and interpret the result.
- فهم متى تستخدم الخوارزمية، وكيف تحمي البيانات من التسريب، وكيف تقرأ النتائج بشكل ناقد.

## 3. Dataset Source / مصدر البيانات
- Dataset / البيانات: **OpenML: diabetes (v1)**
- Downloaded from / مُنزّلة من: [https://www.openml.org/d/37](https://www.openml.org/d/37)
- Original source / المصدر الأصلي: [https://archive.ics.uci.edu/ml/datasets/pima+indians+diabetes](https://archive.ics.uci.edu/ml/datasets/pima+indians+diabetes)
- Rows × columns / الصفوف × الأعمدة: 768 × 9
- Target / الهدف: Whether a Pima Indian patient tested positive for diabetes.
- Acquisition / طريقة الجلب: `openml` via an openly accessible API (no Kaggle credentials used).

**Why this dataset / لماذا هذه البيانات؟** A classic binary clinical dataset where probabilities, recall and precision have real consequences and class imbalance is mild but relevant.

## 4. Problem Definition / تعريف المشكلة
Binary/multiclass classification with interpretable probabilities.

تصنيف ثنائي أو متعدد الفئات مع احتمالات قابلة للتفسير. الهدف في ملف البيانات يسمى `target` دائماً؛ في المشاريع غير المشرفة يُستخدم للتقييم الخارجي فقط.

## 5. EDA Summary / ملخص التحليل الاستكشافي
- Shape / الشكل: `[768, 9]`
- Numerical features / خصائص رقمية: `['preg', 'plas', 'pres', 'skin', 'insu', 'mass', 'pedi', 'age']`
- Categorical features / خصائص فئوية: `['target']`
- Missing values / قيم مفقودة: `none`
- Duplicate rows / صفوف مكررة: `0`
- IQR outliers / قيم شاذة حسب IQR: `{'preg': 4, 'plas': 5, 'pres': 45, 'skin': 1, 'insu': 34, 'mass': 19, 'pedi': 29, 'age': 9}`
- Target / الهدف (categorical): `tested_negative: 500, tested_positive: 268`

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
| `Accuracy` | 0.7143 |
| `Precision_weighted` | 0.7065 |
| `Recall_weighted` | 0.7143 |
| `F1_weighted` | 0.7084 |
| `Precision_positive` | 0.6087 |
| `Recall_positive` | 0.5185 |
| `F1_positive` | 0.5600 |
| `ROC_AUC` | 0.8243 |
| `PR_AUC` | 0.6940 |

**Best hyperparameters / أفضل معلمات:** `{"model__C": 10.0, "model__solver": "liblinear"}`
**Best CV score / أفضل نتيجة تحقق متبادل:** `0.7808`

Metrics are computed on untouched data after tuning. المقاييس محسوبة بعد الضبط على بيانات لم يُستخدم لها التدريب.
The confusion matrix shows which class is confused; ROC/PR curves show threshold behaviour. المصفوفة توضح نوع الخطأ بينما المنحنيات توضح العتبة.

## 10. Key Insights / رؤى رئيسية
- A classic binary clinical dataset where probabilities, recall and precision have real consequences and class imbalance is mild but relevant.
- Fast, probabilistic, explainable, extends to multiclass via softmax.
- المعايير الجيدة لا تعني تلقائياً نموذجاً أفضل؛ راجع نوع الخطأ وتكلفته في المشكلة الحقيقية.

## 11. Limitations / القيود
- Underfits nonlinear data; probabilities can be miscalibrated.
- Dataset-specific limitations are documented in the source metadata.
- Using accuracy alone; treating coefficient magnitude across differently scaled features as comparable.

## 12. How to Run the Project / طريقة التشغيل
```powershell
cd 02_Classification\c01_logistic_regression
python src\data_loader.py
python src\preprocessing.py
python src\train.py
python src\evaluate.py
python src\visualization.py
jupyter notebook notebooks
```

## 13. References / مراجع
- [scikit-learn LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [ISLP Ch. 4](https://www.statlearning.com/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [OpenML](https://www.openml.org/)

---

## Detailed Algorithm Education / شرح الخوارزمية بالتفصيل

1. **What is it? / ما هي؟**
   - EN: Logistic Regression models P(y=1|x) with a linear score passed through the sigmoid function.
   - AR: انحدار لوجستي يحسب احتمال الفئة بعد تمرير درجة خطية عبر sigmoid.
2. **What problem does it solve? / ما المشكلة التي تحلها؟**
   - EN: Binary/multiclass classification with interpretable probabilities.
   - AR: تصنيف ثنائي أو متعدد الفئات مع احتمالات قابلة للتفسير.
3. **Intuition / كيف تعمل حدسياً**
   - EN: A line separates classes, but the sigmoid squashes its score into a probability between 0 and 1.
   - AR: الخط يفصل الفئات، والـ sigmoid يحوّل الدرجة إلى احتمال بين صفر وواحد.
4. **Mathematical foundation / الأساس الرياضي**
   - EN: p = σ(wᵀx+b) = 1/(1+e^{-(wᵀx+b)}); minimize cross-entropy -Σ[y log p + (1-y) log(1-p)].
   - AR: نقلل الإنتروبيا المتقاطعة؛ العقوبة أكبر عندما تكون الثقة عالية والقرار خاطئ.
5. **Important equations / معادلات مهمة**
   - EN: log-odds = log(p/(1-p)) = wᵀx+b. Coefficient exp(wⱼ) is the odds multiplier.
   - AR: لوغاريتم الأرجحة خطي؛ e^wⱼ هو مضاعف الأرجحة عند زيادة الخاصية وحدة واحدة.
6. **Important hyperparameters / معلمات مهمة**
   - EN: C (inverse regularization), penalty, solver, class_weight.
   - AR: C عكسي للتنظيم؛ class_weight يساعد عند عدم توازن الفئات.
7. **How each hyperparameter affects the model / أثر كل معلمة**
   - EN: Small C → stronger regularization; larger C fits training data more closely.
   - AR: C الصغير يعني تنظيماً أقوى والكبير اقتراباً من بيانات التدريب.
8. **When to use it / متى تستخدمها**
   - EN: Baseline classifier, clinical risk, when you need coefficients and probabilities.
   - AR: كخط أساس وفي المخاطر الطبية عندما تحتاج معاملات واحتمالات.
9. **When to avoid it / متى تتجنبها**
   - EN: Highly nonlinear boundaries without engineered features; severe imbalance without weighting.
   - AR: عند حدود غير خطية معقدة أو عدم توازن شديد دون معالجة.
10. **Assumptions / الافتراضات**
   - EN: Linear log-odds, independent observations, little multicollinearity.
   - AR: خطية لوغاريتم الأرجحة واستقلال العينات.
11. **Advantages / المزايا**
   - EN: Fast, probabilistic, explainable, extends to multiclass via softmax.
   - AR: سريع، احتمالي، قابل للشرح، ويمتد متعدد الفئات.
12. **Disadvantages / العيوب**
   - EN: Underfits nonlinear data; probabilities can be miscalibrated.
   - AR: قد لا يلتقط اللاخطية وقد تكون الاحتمالات غير معايرة.
13. **Computational complexity / التعقيد الحسابي**
   - EN: Training O(n p · iterations); prediction O(p).
   - AR: التعقيد خطي تقريباً في العينات والخصائص لكل تكرار.
14. **Common mistakes / أخطاء شائعة**
   - EN: Using accuracy alone; treating coefficient magnitude across differently scaled features as comparable.
   - AR: الاعتماد على accuracy وحدها، أو مقارنة معاملات خصائص غير محجّمة.
15. **Real-world applications / تطبيقات واقعية**
   - EN: Diabetes screening (this project), churn, fraud flags.
   - AR: فحص السكري، تنبؤ التسرب، وعلامات الاحتيال.

### Simple example / مثال بسيط

```python
from sklearn.linear_model import LogisticRegression
clf = LogisticRegression(C=1.0, max_iter=2000).fit(X_train, y_train)
proba = clf.predict_proba(X_test)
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
pipeline = models.build_supervised_pipeline("c01_logistic_regression", X_train) \
    if "classification" in {"regression", "classification"} \
    else models.build_unsupervised_pipeline("c01_logistic_regression", frame.drop(columns=["target"]))
print(type(pipeline.named_steps["model"]).__name__)
```

### Visual explanation / شرح بصري
The confusion matrix shows which class is confused; ROC/PR curves show threshold behaviour. المصفوفة توضح نوع الخطأ بينما المنحنيات توضح العتبة. Open `notebooks/01_Data_Understanding_and_EDA.ipynb` and `notebooks/04_Model_Interpretation.ipynb` for the actual figures and their interpretation.
