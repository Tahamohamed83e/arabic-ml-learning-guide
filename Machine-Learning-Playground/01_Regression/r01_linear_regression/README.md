# Linear Regression — r01_linear_regression

Bilingual educational project / مشروع تعليمي ثنائي اللغة. Algorithm names, Python functions and equations stay in English; Arabic explains the reasoning.

## 1. Project Overview / نظرة عامة
Linear Regression models the target as a weighted sum of inputs plus an intercept: y = Xw + b.

انحدار خطي يفترض أن الهدف مجموع مرجّح للخصائص زائد intercept؛ أي علاقة خطية في المعاملات. المشروع يطبق دورة عمل كاملة من فهم المشكلة إلى تفسير النموذج.

## 2. Learning Objectives / أهداف التعلّم
- Understand when and why `Linear Regression` is appropriate.
- Perform EDA, cleaning, preprocessing and feature engineering without leakage.
- Build and tune a scikit-learn Pipeline and interpret the result.
- فهم متى تستخدم الخوارزمية، وكيف تحمي البيانات من التسريب، وكيف تقرأ النتائج بشكل ناقد.

## 3. Dataset Source / مصدر البيانات
- Dataset / البيانات: **scikit-learn: load_diabetes**
- Downloaded from / مُنزّلة من: [https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html)
- Rows × columns / الصفوف × الأعمدة: 442 × 11
- Target / الهدف: Quantitative measure of diabetes progression after one year (larger = worse).
- Acquisition / طريقة الجلب: `sklearn` via an openly accessible API (no Kaggle credentials used).

**Why this dataset / لماذا هذه البيانات؟** Ten standardized clinical predictors and a continuous target make the linear assumption visible, testable and easy to diagnose with residual plots.

## 4. Problem Definition / تعريف المشكلة
Predicts a continuous value and estimates how each feature is associated with it.

يتنبأ بقيمة مستمرة ويوضح اتجاه وتأثير كل خاصية. الهدف في ملف البيانات يسمى `target` دائماً؛ في المشاريع غير المشرفة يُستخدم للتقييم الخارجي فقط.

## 5. EDA Summary / ملخص التحليل الاستكشافي
- Shape / الشكل: `[442, 11]`
- Numerical features / خصائص رقمية: `['age', 'sex', 'bmi', 'bp', 's1', 's2', 's3', 's4', 's5', 's6']`
- Categorical features / خصائص فئوية: `[]`
- Missing values / قيم مفقودة: `none`
- Duplicate rows / صفوف مكررة: `0`
- IQR outliers / قيم شاذة حسب IQR: `{'age': 0, 'sex': 0, 'bmi': 3, 'bp': 0, 's1': 8, 's2': 7, 's3': 7, 's4': 4, 's5': 4, 's6': 9}`
- Target / الهدف (continuous): `count: 442.0, mean: 152.1334841629, std: 77.093004533, min: 25.0, 25%: 87.0, 50%: 140.5`

Figures are in `reports/figures/` with titles, labelled axes and explanations in the notebooks. الصور تحمل عناوين ومحاور واضحة وشروحاً داخل الدفتر الأول.

## 6. Preprocessing Steps / خطوات المعالجة
- Split before fitting any transformer (stratified for classification).
- Median imputation + scaling for numeric features; mode imputation + one-hot encoding for categorical ones.
- Deterministic feature engineering only; see notebook 02 and `src/preprocessing.py`.
- التقسيم أولاً، ثم تعلم التعويض والتحجيم والترميز من بيانات التدريب فقط.

## 7. Pipeline Architecture / بنية المسار
Pipeline: `ColumnTransformer(num: SimpleImputer→Scaler, cat: SimpleImputer→OneHotEncoder)` → `[PolynomialFeatures→Scaler for polynomial]` → regressor. Split first; GridSearchCV refits preprocessing in each fold.

## 8. Model Training / تدريب النموذج
- `random_state=42`; cross-validation via `StratifiedKFold` (classification) or `KFold` (regression).
- Hyperparameters are tuned through the Pipeline; see `reports/training_summary.json`.

## 9. Evaluation Results / نتائج التقييم
| Metric | Value |
|---|---:|
| `MAE` | 42.7941 |
| `MSE` | 2900.1936 |
| `RMSE` | 53.8534 |
| `R2` | 0.4526 |
| `Adjusted_R2` | 0.3824 |
| `n_samples` | 89 |
| `n_features` | 10 |

**Best hyperparameters / أفضل معلمات:** `{"model__fit_intercept": true}`
**Best CV score / أفضل نتيجة تحقق متبادل:** `-55.3946`

Metrics are computed on untouched data after tuning. المقاييس محسوبة بعد الضبط على بيانات لم يُستخدم لها التدريب.
Residual plots show whether errors are random; coefficient bars show signed effects. صور الأخطاء توضح إن كان النموذج منهجياً أم لا.

## 10. Key Insights / رؤى رئيسية
- Ten standardized clinical predictors and a continuous target make the linear assumption visible, testable and easy to diagnose with residual plots.
- Fast, transparent coefficients, easy to explain and implement.
- المعايير الجيدة لا تعني تلقائياً نموذجاً أفضل؛ راجع نوع الخطأ وتكلفته في المشكلة الحقيقية.

## 11. Limitations / القيود
- Underfits nonlinear data; sensitive to outliers and correlated predictors.
- Real clinical dataset distributed with scikit-learn (originally from the UCI diabetes study).
- Fitting the scaler before splitting; interpreting correlation as causation; ignoring residual patterns.

## 12. How to Run the Project / طريقة التشغيل
```powershell
cd 01_Regression\r01_linear_regression
python src\data_loader.py
python src\preprocessing.py
python src\train.py
python src\evaluate.py
python src\visualization.py
jupyter notebook notebooks
```

## 13. References / مراجع
- [scikit-learn Linear Models](https://scikit-learn.org/stable/modules/linear_model.html)
- [ISLP, Ch. 3](https://www.statlearning.com/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [OpenML](https://www.openml.org/)

---

## Detailed Algorithm Education / شرح الخوارزمية بالتفصيل

1. **What is it? / ما هي؟**
   - EN: Linear Regression models the target as a weighted sum of inputs plus an intercept: y = Xw + b.
   - AR: انحدار خطي يفترض أن الهدف مجموع مرجّح للخصائص زائد intercept؛ أي علاقة خطية في المعاملات.
2. **What problem does it solve? / ما المشكلة التي تحلها؟**
   - EN: Predicts a continuous value and estimates how each feature is associated with it.
   - AR: يتنبأ بقيمة مستمرة ويوضح اتجاه وتأثير كل خاصية.
3. **Intuition / كيف تعمل حدسياً**
   - EN:  Imagine drawing the best-fitting straight line (or hyperplane) through points; 'best' means smallest squared vertical distance.
   - AR: تخيل رسم خط (أو مستوى) يمر وسط النقاط بأقل مجموع مربعات للفروق الرأسية.
4. **Mathematical foundation / الأساس الرياضي**
   - EN: Minimize RSS(w,b) = Σ(y_i - x_iᵀw - b)². The closed-form solution is w = (XᵀX)⁻¹Xᵀy when XᵀX is invertible.
   - AR: نقلل مجموع مربعات الأخطاء؛ الحل التحليلي موجود إذا كانت مصفوفة XᵀX قابلة للعكس.
5. **Important equations / معادلات مهمة**
   - EN: ŷ = Xw + b; MSE = (1/n)Σ(y_i-ŷ_i)²; R² = 1 - SS_res/SS_tot.
   - AR: ŷ هي القيمة المتوقعة؛ MSE يقيس متوسط الخطأ؛ R² يقيس نسبة التباين المفسّر.
6. **Important hyperparameters / معلمات مهمة**
   - EN: fit_intercept, positive, and (in regularized variants) alpha. In this project we also tune fit_intercept.
   - AR: من أهمها fit_intercept و alpha في النسخ المنظّمة؛ إضافة intercept تسمح للخط بعدم المرور عبر الصفر.
7. **How each hyperparameter affects the model / أثر كل معلمة**
   - EN: fit_intercept=True lets the line shift vertically; removing it forces predictions through the origin and can bias results.
   - AR: إلغاء intercept يفرض أن يمر الخط من الصفر وقد يفسد التوقّع إذا كان ذلك غير منطقي.
8. **When to use it / متى تستخدمها**
   - EN: Baseline modelling, interpretable trends, and when relationships are approximately linear.
   - AR: كخط أساس وللعلاقات الخطية التقريبية عندما تحتاج تفسيراً بسيطاً.
9. **When to avoid it / متى تتجنبها**
   - EN: Strong curvature, interactions not engineered, heavy outliers, or non-independent errors.
   - AR: عند وجود انحناء واضح أو قيم شاذة قوية أو اعتماد زمني بين العينات.
10. **Assumptions / الافتراضات**
   - EN: Linearity in parameters, approximate homoscedasticity, independent errors, little multicollinearity.
   - AR: خطية في المعاملات، ثبات تباين الأخطاء تقريباً، استقلال الأخطاء، وعدم تعدد ارتباط قوي بين الخصائص.
11. **Advantages / المزايا**
   - EN: Fast, transparent coefficients, easy to explain and implement.
   - AR: سريع، معاملاته مفهومة، وسهل الشرح والتنفيذ.
12. **Disadvantages / العيوب**
   - EN: Underfits nonlinear data; sensitive to outliers and correlated predictors.
   - AR: قد يفشل في العلاقات غير الخطية ويتأثر بالقيم الشاذة والارتباط بين الخصائص.
13. **Computational complexity / التعقيد الحسابي**
   - EN: Training O(n p²) for the normal equations or O(n p) per gradient step; prediction O(p).
   - AR: التعقيد التدريبي O(n p²) بالحل التحليلي، والتنبؤ O(p).
14. **Common mistakes / أخطاء شائعة**
   - EN: Fitting the scaler before splitting; interpreting correlation as causation; ignoring residual patterns.
   - AR: من الأخطاء تحجيم البيانات قبل التقسيم، وتفسير الارتباط كسببية، وتجاهل نمط الأخطاء.
15. **Real-world applications / تطبيقات واقعية**
   - EN: House-price baselines, demand trends, clinical progression scores (this project).
   - AR: توقع الأسعار كخط أساس، اتجاهات الطلب، ومؤشرات تطور المرض في هذا المشروع.

### Simple example / مثال بسيط

```python
from sklearn.linear_model import LinearRegression
model = LinearRegression().fit(X_train, y_train)
predictions = model.predict(X_test)  # pipeline handles scaling/imputation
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
pipeline = models.build_supervised_pipeline("r01_linear_regression", X_train) \
    if "regression" in {"regression", "classification"} \
    else models.build_unsupervised_pipeline("r01_linear_regression", frame.drop(columns=["target"]))
print(type(pipeline.named_steps["model"]).__name__)
```

### Visual explanation / شرح بصري
Residual plots show whether errors are random; coefficient bars show signed effects. صور الأخطاء توضح إن كان النموذج منهجياً أم لا. Open `notebooks/01_Data_Understanding_and_EDA.ipynb` and `notebooks/04_Model_Interpretation.ipynb` for the actual figures and their interpretation.
