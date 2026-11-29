# Ridge Regression — r03_ridge_regression

Bilingual educational project / مشروع تعليمي ثنائي اللغة. Algorithm names, Python functions and equations stay in English; Arabic explains the reasoning.

## 1. Project Overview / نظرة عامة
Ridge Regression adds an L2 penalty λΣwⱼ² to the least-squares objective.

انحدار Ridge يضيف عقوبة L2 تمنع المعاملات الكبيرة دون حذف الخصائص. المشروع يطبق دورة عمل كاملة من فهم المشكلة إلى تفسير النموذج.

## 2. Learning Objectives / أهداف التعلّم
- Understand when and why `Ridge Regression` is appropriate.
- Perform EDA, cleaning, preprocessing and feature engineering without leakage.
- Build and tune a scikit-learn Pipeline and interpret the result.
- فهم متى تستخدم الخوارزمية، وكيف تحمي البيانات من التسريب، وكيف تقرأ النتائج بشكل ناقد.

## 3. Dataset Source / مصدر البيانات
- Dataset / البيانات: **OpenML: auto93 (v1)**
- Downloaded from / مُنزّلة من: [https://www.openml.org/d/569](https://www.openml.org/d/569)
- Original source / المصدر الأصلي: [https://archive.ics.uci.edu/ml/datasets/auto+mpg](https://archive.ics.uci.edu/ml/datasets/auto+mpg)
- Rows × columns / الصفوف × الأعمدة: 93 × 23
- Target / الهدف: Midrange price of a 1993 car model, in thousands of USD (OpenML target 'class').
- Acquisition / طريقة الجلب: `openml` via an openly accessible API (no Kaggle credentials used).

**Why this dataset / لماذا هذه البيانات؟** Only 93 observations but 21 correlated predictors (engine size, horsepower, weight, MPG...); multicollinearity makes L2 shrinkage instructive.

## 4. Problem Definition / تعريف المشكلة
Stabilizes linear models when predictors are correlated or numerous.

يقلل عدم الاستقرار عندما تكون الخصائص مرتبطة أو كثيرة. الهدف في ملف البيانات يسمى `target` دائماً؛ في المشاريع غير المشرفة يُستخدم للتقييم الخارجي فقط.

## 5. EDA Summary / ملخص التحليل الاستكشافي
- Shape / الشكل: `[93, 23]`
- Numerical features / خصائص رقمية: `['City_MPG', 'Highway_MPG', 'Air_Bags_standard', 'Drive_train_type', 'Number_of_cylinders', 'Engine_size', 'Horsepower', 'RPM', 'Engine_revolutions_per_mile', 'Manual_transmission_available', 'Fuel_tank_capacity', 'Passenger_capacity', 'Length', 'Wheelbase', 'Width', 'U-turn_space', 'Rear_seat_room', 'Luggage_capacity', 'Weight', 'Domestic']`
- Categorical features / خصائص فئوية: `['Manufacturer', 'Type']`
- Missing values / قيم مفقودة: `{'Number_of_cylinders': 1, 'Rear_seat_room': 2, 'Luggage_capacity': 11}`
- Duplicate rows / صفوف مكررة: `0`
- IQR outliers / قيم شاذة حسب IQR: `{'City_MPG': 3, 'Highway_MPG': 4, 'Air_Bags_standard': 0, 'Drive_train_type': 26, 'Number_of_cylinders': 0, 'Engine_size': 2, 'Horsepower': 4, 'RPM': 0, 'Engine_revolutions_per_mile': 2, 'Manual_transmission_available': 0, 'Fuel_tank_capacity': 1, 'Passenger_capacity': 0, 'Length': 2, 'Wheelbase': 0, 'Width': 0, 'U-turn_space': 0, 'Rear_seat_room': 1, 'Luggage_capacity': 5, 'Weight': 0, 'Domestic': 0}`
- Target / الهدف (continuous): `count: 93.0, mean: 19.5096774194, std: 9.6594295506, min: 7.4, 25%: 12.2, 50%: 17.7`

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
| `MAE` | 2.7137 |
| `MSE` | 12.8128 |
| `RMSE` | 3.5795 |
| `R2` | 0.8658 |
| `Adjusted_R2` | None |
| `n_samples` | 19 |
| `n_features` | 24 |

**Best hyperparameters / أفضل معلمات:** `{"model__alpha": 1.0}`
**Best CV score / أفضل نتيجة تحقق متبادل:** `-5.0581`

Metrics are computed on untouched data after tuning. المقاييس محسوبة بعد الضبط على بيانات لم يُستخدم لها التدريب.
Residual plots show whether errors are random; coefficient bars show signed effects. صور الأخطاء توضح إن كان النموذج منهجياً أم لا.

## 10. Key Insights / رؤى رئيسية
- Only 93 observations but 21 correlated predictors (engine size, horsepower, weight, MPG...); multicollinearity makes L2 shrinkage instructive.
- Handles multicollinearity, deterministic, keeps all information.
- المعايير الجيدة لا تعني تلقائياً نموذجاً أفضل؛ راجع نوع الخطأ وتكلفته في المشكلة الحقيقية.

## 11. Limitations / القيود
- No automatic feature selection; introduces bias.
- The OpenML description confirms that the target is midrange price; original source: Consumer Reports 1993 / UCI auto data.
- Not standardizing before penalty; tuning alpha on the test set.

## 12. How to Run the Project / طريقة التشغيل
```powershell
cd 01_Regression\r03_ridge_regression
python src\data_loader.py
python src\preprocessing.py
python src\train.py
python src\evaluate.py
python src\visualization.py
jupyter notebook notebooks
```

## 13. References / مراجع
- [scikit-learn Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)
- [ISLP Ch. 6](https://www.statlearning.com/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [OpenML](https://www.openml.org/)

---

## Detailed Algorithm Education / شرح الخوارزمية بالتفصيل

1. **What is it? / ما هي؟**
   - EN: Ridge Regression adds an L2 penalty λΣwⱼ² to the least-squares objective.
   - AR: انحدار Ridge يضيف عقوبة L2 تمنع المعاملات الكبيرة دون حذف الخصائص.
2. **What problem does it solve? / ما المشكلة التي تحلها؟**
   - EN: Stabilizes linear models when predictors are correlated or numerous.
   - AR: يقلل عدم الاستقرار عندما تكون الخصائص مرتبطة أو كثيرة.
3. **Intuition / كيف تعمل حدسياً**
   - EN: Shrink extreme coefficients toward zero instead of deleting features: compromise between fit and simplicity.
   - AR: بدل حذف الخاصية، نُصغّر معاملها؛ حل وسط بين الملاءمة والبساطة.
4. **Mathematical foundation / الأساس الرياضي**
   - EN: min_w ‖y-Xw‖² + λ‖w‖². Closed form: w = (XᵀX + λI)⁻¹Xᵀy.
   - AR: المصفوفة I تجعل الحل موجوداً حتى لو كان XᵀX شبه مفرد.
5. **Important equations / معادلات مهمة**
   - EN: λ=0 → OLS; λ→∞ → coefficients → 0. Intercept is normally not penalized.
   - AR: λ=0 يعود للانحدار العادي، وλ الكبير يدفع المعاملات إلى الصفر؛ الـ intercept عادة لا يُعاقب.
6. **Important hyperparameters / معلمات مهمة**
   - EN: alpha (λ), solver, fit_intercept.
   - AR: alpha هو قوة التنظيم؛ كلما زاد زاد الانحياز وقتل التباين.
7. **How each hyperparameter affects the model / أثر كل معلمة**
   - EN: Larger alpha → lower variance, higher bias; small alpha behaves like OLS.
   - AR: زيادة alpha تقلل التباين وتزيد الانحياز؛ القيمة الصغيرة تشبه الانحدار العادي.
8. **When to use it / متى تستخدمها**
   - EN: Many correlated predictors, small n relative to p, prediction focus.
   - AR: عند كثرة الخصائص المرتبطة وقلة العينات والهدف هو التوقع.
9. **When to avoid it / متى تتجنبها**
   - EN: When a sparse, feature-selected explanation is required.
   - AR: عندما تحتاج تفسيراً بخصائص قليلة فقط.
10. **Assumptions / الافتراضات**
   - EN: Linear model, standardized features so the penalty is fair.
   - AR: يجب تحجيم الخصائص حتى تكون العقوبة عادلة بينها.
11. **Advantages / المزايا**
   - EN: Handles multicollinearity, deterministic, keeps all information.
   - AR: يتعامل مع التعدد الخطي، نتيجة ثابتة، ولا يفقد معلومات الخصائص.
12. **Disadvantages / العيوب**
   - EN: No automatic feature selection; introduces bias.
   - AR: لا يختار الخصائص تلقائياً ويُدخل انحيازاً.
13. **Computational complexity / التعقيد الحسابي**
   - EN: Similar to OLS: O(n p² + p³) with the closed form.
   - AR: قريب من الانحدار العادي.
14. **Common mistakes / أخطاء شائعة**
   - EN: Not standardizing before penalty; tuning alpha on the test set.
   - AR: عدم التحجيم قبل العقوبة، أو ضبط alpha على بيانات الاختبار.
15. **Real-world applications / تطبيقات واقعية**
   - EN: Car price prediction from correlated specs (this project), genomics, finance.
   - AR: توقّع أسعار السيارات من مواصفات مترابطة، الجينومات، والمالية.

### Simple example / مثال بسيط

```python
from sklearn.linear_model import Ridge
model = Ridge(alpha=10.0).fit(X_train_scaled, y_train)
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
pipeline = models.build_supervised_pipeline("r03_ridge_regression", X_train) \
    if "regression" in {"regression", "classification"} \
    else models.build_unsupervised_pipeline("r03_ridge_regression", frame.drop(columns=["target"]))
print(type(pipeline.named_steps["model"]).__name__)
```

### Visual explanation / شرح بصري
Residual plots show whether errors are random; coefficient bars show signed effects. صور الأخطاء توضح إن كان النموذج منهجياً أم لا. Open `notebooks/01_Data_Understanding_and_EDA.ipynb` and `notebooks/04_Model_Interpretation.ipynb` for the actual figures and their interpretation.
