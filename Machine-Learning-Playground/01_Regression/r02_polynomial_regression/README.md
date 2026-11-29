# Polynomial Regression — r02_polynomial_regression

Bilingual educational project / مشروع تعليمي ثنائي اللغة. Algorithm names, Python functions and equations stay in English; Arabic explains the reasoning.

## 1. Project Overview / نظرة عامة
Polynomial Regression extends linear regression with powers and interactions of original features, e.g. x², x₁x₂.

انحدار متعدد الحدود يضيف قوى وتفاعلات للخصائص ثم يبقى خطياً من حيث المعاملات. المشروع يطبق دورة عمل كاملة من فهم المشكلة إلى تفسير النموذج.

## 2. Learning Objectives / أهداف التعلّم
- Understand when and why `Polynomial Regression` is appropriate.
- Perform EDA, cleaning, preprocessing and feature engineering without leakage.
- Build and tune a scikit-learn Pipeline and interpret the result.
- فهم متى تستخدم الخوارزمية، وكيف تحمي البيانات من التسريب، وكيف تقرأ النتائج بشكل ناقد.

## 3. Dataset Source / مصدر البيانات
- Dataset / البيانات: **scikit-learn: fetch_california_housing**
- Downloaded from / مُنزّلة من: [https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html)
- Rows × columns / الصفوف × الأعمدة: 5000 × 9
- Target / الهدف: Median house value in California districts, in units of 100,000 USD.
- Acquisition / طريقة الجلب: `sklearn` via an openly accessible API (no Kaggle credentials used).

**Why this dataset / لماذا هذه البيانات؟** Clear nonlinear relationships between location/income/age features and house value; polynomial terms and interaction effects are easy to motivate.

## 4. Problem Definition / تعريف المشكلة
Models curvature while reusing the linear-model machinery.

نمذجة الانحناء مع الحفاظ على أدوات الانحدار الخطي. الهدف في ملف البيانات يسمى `target` دائماً؛ في المشاريع غير المشرفة يُستخدم للتقييم الخارجي فقط.

## 5. EDA Summary / ملخص التحليل الاستكشافي
- Shape / الشكل: `[5000, 9]`
- Numerical features / خصائص رقمية: `['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup', 'Latitude', 'Longitude']`
- Categorical features / خصائص فئوية: `[]`
- Missing values / قيم مفقودة: `none`
- Duplicate rows / صفوف مكررة: `0`
- IQR outliers / قيم شاذة حسب IQR: `{'MedInc': 175, 'HouseAge': 0, 'AveRooms': 112, 'AveBedrms': 333, 'Population': 303, 'AveOccup': 166, 'Latitude': 0, 'Longitude': 0}`
- Target / الهدف (continuous): `count: 5000.0, mean: 2.05902765, std: 1.1489582131, min: 0.14999, 25%: 1.19375, 50%: 1.795`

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
| `MAE` | 0.5221 |
| `MSE` | 0.5012 |
| `RMSE` | 0.7080 |
| `R2` | 0.6289 |
| `Adjusted_R2` | 0.6259 |
| `n_samples` | 1000 |
| `n_features` | 8 |

**Best hyperparameters / أفضل معلمات:** `{"model__fit_intercept": true, "poly__degree": 1}`
**Best CV score / أفضل نتيجة تحقق متبادل:** `-0.7428`

Metrics are computed on untouched data after tuning. المقاييس محسوبة بعد الضبط على بيانات لم يُستخدم لها التدريب.
Residual plots show whether errors are random; coefficient bars show signed effects. صور الأخطاء توضح إن كان النموذج منهجياً أم لا.

## 10. Key Insights / رؤى رئيسية
- Clear nonlinear relationships between location/income/age features and house value; polynomial terms and interaction effects are easy to motivate.
- Simple way to model nonlinear effects; interpretable coefficients for powers.
- المعايير الجيدة لا تعني تلقائياً نموذجاً أفضل؛ راجع نوع الخطأ وتكلفته في المشكلة الحقيقية.

## 11. Limitations / القيود
- Feature explosion, overfitting, poor extrapolation.
- 20,640 districts; the EDA samples rows for pairplots to keep computation reasonable.
- Not scaling after PolynomialFeatures; using a high degree without validation; extrapolating.

## 12. How to Run the Project / طريقة التشغيل
```powershell
cd 01_Regression\r02_polynomial_regression
python src\data_loader.py
python src\preprocessing.py
python src\train.py
python src\evaluate.py
python src\visualization.py
jupyter notebook notebooks
```

## 13. References / مراجع
- [scikit-learn Polynomial Features](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html)
- [ESL Ch. 5](https://hastie.su.domains/ElemStatLearn/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [OpenML](https://www.openml.org/)

---

## Detailed Algorithm Education / شرح الخوارزمية بالتفصيل

1. **What is it? / ما هي؟**
   - EN: Polynomial Regression extends linear regression with powers and interactions of original features, e.g. x², x₁x₂.
   - AR: انحدار متعدد الحدود يضيف قوى وتفاعلات للخصائص ثم يبقى خطياً من حيث المعاملات.
2. **What problem does it solve? / ما المشكلة التي تحلها؟**
   - EN: Models curvature while reusing the linear-model machinery.
   - AR: نمذجة الانحناء مع الحفاظ على أدوات الانحدار الخطي.
3. **Intuition / كيف تعمل حدسياً**
   - EN: A straight line cannot bend; adding x² lets the fitted curve turn, like fitting a parabola through a scatter.
   - AR: الخط المستقيم لا ينحني؛ إضافة x² تسمح للمنحنى بالدوران كالقطع المكافئ.
4. **Mathematical foundation / الأساس الرياضي**
   - EN: ŷ = β₀ + β₁x + β₂x² + ...; with multiple features PolynomialFeatures generates all terms up to degree d.
   - AR: المعادلة تضيف حدوداً مثل x²؛ عدد الحدود ينمو خيارياً مع الدرجة d.
5. **Important equations / معادلات مهمة**
   - EN: Feature count after expansion = C(p+d, d) - 1 (without bias). Regularization often needed for d≥3.
   - AR: عدد الخصائص بعد التوسيع = C(p+d, d) - 1؛ لذلك الدرجات العالية تحتاج تنظيماً.
6. **Important hyperparameters / معلمات مهمة**
   - EN: degree, include_bias; plus Ridge/Lasso alpha if regularized.
   - AR: الدرجة degree أهم معلمة؛ زيادتها تزيد المرونة وتخطر التفرط.
7. **How each hyperparameter affects the model / أثر كل معلمة**
   - EN: degree=1 is linear; degree=2 captures one bend; degree≥3 can oscillate wildly near data edges.
   - AR: الدرجة 1 خطية، 2 تسمح بانحناء واحد، والدرجات الأعلى قد تتذبذب عند الحواف.
8. **When to use it / متى تستخدمها**
   - EN: Small number of features with visible curvature and enough samples.
   - AR: عدد خصائص قليل مع انحناء واضح وعينات كافية.
9. **When to avoid it / متى تتجنبها**
   - EN: High-dimensional inputs, extrapolation far outside training range, tiny datasets.
   - AR: عند كثرة الخصائص أو التوقع خارج نطاق التدريب أو قلة العينات.
10. **Assumptions / الافتراضات**
   - EN: Same as linear regression on the expanded feature matrix; scaled polynomial terms improve conditioning.
   - AR: نفس افتراضات الانحدار الخطي بعد توسيع المصفوفة، مع أهمية تحجيم الحدود الجديدة.
11. **Advantages / المزايا**
   - EN: Simple way to model nonlinear effects; interpretable coefficients for powers.
   - AR: طريقة بسيطة لالتقاط اللاخطية وتبقى المعاملات قابلة للتفسير.
12. **Disadvantages / العيوب**
   - EN: Feature explosion, overfitting, poor extrapolation.
   - AR: انفجار عدد الخصائص، التفرط، وضعف التوقع خارج النطاق.
13. **Computational complexity / التعقيد الحسابي**
   - EN: O(n C(p+d,d)²) for normal equations; grows quickly with degree.
   - AR: ينمو بسرعة مع الدرجة بسبب عدد الحدود.
14. **Common mistakes / أخطاء شائعة**
   - EN: Not scaling after PolynomialFeatures; using a high degree without validation; extrapolating.
   - AR: نسيان التحجيم بعد توسيع الحدود، واختيار درجة عالية بلا تحقق، والتوقع خارج النطاق.
15. **Real-world applications / تطبيقات واقعية**
   - EN: House value vs income/age (this project), dose-response curves, calibration curves.
   - AR: قيمة المنازل مقابل الدخل والعمر، منحنيات الجرعة، ومنحنيات المعايرة.

### Simple example / مثال بسيط

```python
from sklearn.preprocessing import PolynomialFeatures
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X_train)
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
pipeline = models.build_supervised_pipeline("r02_polynomial_regression", X_train) \
    if "regression" in {"regression", "classification"} \
    else models.build_unsupervised_pipeline("r02_polynomial_regression", frame.drop(columns=["target"]))
print(type(pipeline.named_steps["model"]).__name__)
```

### Visual explanation / شرح بصري
Residual plots show whether errors are random; coefficient bars show signed effects. صور الأخطاء توضح إن كان النموذج منهجياً أم لا. Open `notebooks/01_Data_Understanding_and_EDA.ipynb` and `notebooks/04_Model_Interpretation.ipynb` for the actual figures and their interpretation.
