# Lasso Regression — r04_lasso_regression

Bilingual educational project / مشروع تعليمي ثنائي اللغة. Algorithm names, Python functions and equations stay in English; Arabic explains the reasoning.

## 1. Project Overview / نظرة عامة
Lasso (Least Absolute Shrinkage and Selection Operator) adds an L1 penalty λΣ|wⱼ|.

Lasso يضيف عقوبة L1 تستطيع جعل بعض المعاملات صفراً تماماً. المشروع يطبق دورة عمل كاملة من فهم المشكلة إلى تفسير النموذج.

## 2. Learning Objectives / أهداف التعلّم
- Understand when and why `Lasso Regression` is appropriate.
- Perform EDA, cleaning, preprocessing and feature engineering without leakage.
- Build and tune a scikit-learn Pipeline and interpret the result.
- فهم متى تستخدم الخوارزمية، وكيف تحمي البيانات من التسريب، وكيف تقرأ النتائج بشكل ناقد.

## 3. Dataset Source / مصدر البيانات
- Dataset / البيانات: **OpenML: bodyfat (v1)**
- Downloaded from / مُنزّلة من: [https://www.openml.org/d/560](https://www.openml.org/d/560)
- Original source / المصدر الأصلي: [http://tunedit.org/repo/UCI/numeric/bodyfat.arff](http://tunedit.org/repo/UCI/numeric/bodyfat.arff)
- Rows × columns / الصفوف × الأعمدة: 252 × 15
- Target / الهدف: Body fat percentage estimated by underwater weighing (OpenML target 'class').
- Acquisition / طريقة الجلب: `openml` via an openly accessible API (no Kaggle credentials used).

**Why this dataset / لماذا هذه البيانات؟** Anatomical measurements are highly correlated; L1 penalisation demonstrates automatic feature selection on a small real dataset.

## 4. Problem Definition / تعريف المشكلة
Performs regression and automatic feature selection at once.

يجمع بين التوقع واختيار الخصائص. الهدف في ملف البيانات يسمى `target` دائماً؛ في المشاريع غير المشرفة يُستخدم للتقييم الخارجي فقط.

## 5. EDA Summary / ملخص التحليل الاستكشافي
- Shape / الشكل: `[252, 15]`
- Numerical features / خصائص رقمية: `['Density', 'Age', 'Weight', 'Height', 'Neck', 'Chest', 'Abdomen', 'Hip', 'Thigh', 'Knee', 'Ankle', 'Biceps', 'Forearm', 'Wrist']`
- Categorical features / خصائص فئوية: `[]`
- Missing values / قيم مفقودة: `none`
- Duplicate rows / صفوف مكررة: `0`
- IQR outliers / قيم شاذة حسب IQR: `{'Density': 1, 'Age': 0, 'Weight': 2, 'Height': 1, 'Neck': 3, 'Chest': 2, 'Abdomen': 3, 'Hip': 3, 'Thigh': 4, 'Knee': 3, 'Ankle': 3, 'Biceps': 1, 'Forearm': 5, 'Wrist': 4}`
- Target / الهدف (continuous): `count: 252.0, mean: 19.1507936508, std: 8.368740413, min: 0.0, 25%: 12.475, 50%: 19.2`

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
| `MAE` | 0.4462 |
| `MSE` | 0.2817 |
| `RMSE` | 0.5307 |
| `R2` | 0.9939 |
| `Adjusted_R2` | 0.9913 |
| `n_samples` | 51 |
| `n_features` | 15 |

**Best hyperparameters / أفضل معلمات:** `{"model__alpha": 0.1}`
**Best CV score / أفضل نتيجة تحقق متبادل:** `-1.3101`

Metrics are computed on untouched data after tuning. المقاييس محسوبة بعد الضبط على بيانات لم يُستخدم لها التدريب.
Residual plots show whether errors are random; coefficient bars show signed effects. صور الأخطاء توضح إن كان النموذج منهجياً أم لا.

## 10. Key Insights / رؤى رئيسية
- Anatomical measurements are highly correlated; L1 penalisation demonstrates automatic feature selection on a small real dataset.
- Feature selection, interpretable, often good prediction with few signals.
- المعايير الجيدة لا تعني تلقائياً نموذجاً أفضل؛ راجع نوع الخطأ وتكلفته في المشكلة الحقيقية.

## 11. Limitations / القيود
- Unstable selection with correlated features; biased coefficients.
- Dataset-specific limitations are documented in the source metadata.
- Running coefficients on unscaled data; trusting one feature set without stability checks.

## 12. How to Run the Project / طريقة التشغيل
```powershell
cd 01_Regression\r04_lasso_regression
python src\data_loader.py
python src\preprocessing.py
python src\train.py
python src\evaluate.py
python src\visualization.py
jupyter notebook notebooks
```

## 13. References / مراجع
- [scikit-learn Lasso](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html)
- [ISLP Ch. 6](https://www.statlearning.com/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [OpenML](https://www.openml.org/)

---

## Detailed Algorithm Education / شرح الخوارزمية بالتفصيل

1. **What is it? / ما هي؟**
   - EN: Lasso (Least Absolute Shrinkage and Selection Operator) adds an L1 penalty λΣ|wⱼ|.
   - AR: Lasso يضيف عقوبة L1 تستطيع جعل بعض المعاملات صفراً تماماً.
2. **What problem does it solve? / ما المشكلة التي تحلها؟**
   - EN: Performs regression and automatic feature selection at once.
   - AR: يجمع بين التوقع واختيار الخصائص.
3. **Intuition / كيف تعمل حدسياً**
   - EN: The L1 constraint region has corners; the optimum often lands on a corner, zeroing a coefficient.
   - AR: منطقة L1 لها زوايا حادة؛ الحل غالباً يستقر عند زاوية فيصبح معامل ما صفراً.
4. **Mathematical foundation / الأساس الرياضي**
   - EN: min_w ‖y-Xw‖² + λ‖w‖₁. No simple closed form; coordinate descent is typical.
   - AR: الحل لا صيغة مغلقة بسيطة؛ يُحل عادةً بـ coordinate descent.
5. **Important equations / معادلات مهمة**
   - EN: Larger λ → more zero coefficients; the regularization path shows when each feature enters.
   - AR: زيادة λ تزيد عدد المعاملات الصفرية؛ المسار التنظيمي يوضح متى تدخل كل خاصية.
6. **Important hyperparameters / معلمات مهمة**
   - EN: alpha (λ), max_iter, tol, selection.
   - AR: alpha يتحكم بعدد الخصائص المختارة؛ max_iter يضمن التقارب.
7. **How each hyperparameter affects the model / أثر كل معلمة**
   - EN: Strong alpha gives a sparse but biased model; tiny alpha behaves like OLS.
   - AR: alpha الكبير يعطي نموذجاً قليلاً لكن متحيزاً.
8. **When to use it / متى تستخدمها**
   - EN: Suspect only a few features matter; want an interpretable sparse model.
   - AR: عند الاعتقاد أن قلة من الخصائص مهمة وتريد تفسيراً مختصراً.
9. **When to avoid it / متى تتجنبها**
   - EN: Highly correlated groups where which member is chosen is arbitrary.
   - AR: عند ارتباط خصائص بقوة حيث يصبح اختيار واحدة منها عشوائياً.
10. **Assumptions / الافتراضات**
   - EN: Linear relationship, standardized features, meaningful sparsity.
   - AR: علاقة خطية، خصائص محجّمة، وافتراض أن التناثر حقيقي.
11. **Advantages / المزايا**
   - EN: Feature selection, interpretable, often good prediction with few signals.
   - AR: اختيار خصائص مدمج، تفسير أسهل، وأداء جيد مع إشارات قليلة.
12. **Disadvantages / العيوب**
   - EN: Unstable selection with correlated features; biased coefficients.
   - AR: اختياره غير مستقر مع الارتباط العالي ومعاملاته متحيزة.
13. **Computational complexity / التعقيد الحسابي**
   - EN: Coordinate descent roughly O(n p) per iteration, converging in practice quickly.
   - AR: خوارزمية إحداثيات سريعة عملياً.
14. **Common mistakes / أخطاء شائعة**
   - EN: Running coefficients on unscaled data; trusting one feature set without stability checks.
   - AR: تطبيق العقوبة على بيانات غير محجّمة، أو الثقة باختيار واحد دون فحص الاستقرار.
15. **Real-world applications / تطبيقات واقعية**
   - EN: Body-fat percentage from anatomical measures (this project), sparse genomics.
   - AR: نسبة الدهون من قياسات الجسم، والجينومات المتناثرة.

### Simple example / مثال بسيط

```python
from sklearn.linear_model import Lasso
model = Lasso(alpha=0.01, max_iter=10000).fit(X_train, y_train)
selected = model.coef_ != 0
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
pipeline = models.build_supervised_pipeline("r04_lasso_regression", X_train) \
    if "regression" in {"regression", "classification"} \
    else models.build_unsupervised_pipeline("r04_lasso_regression", frame.drop(columns=["target"]))
print(type(pipeline.named_steps["model"]).__name__)
```

### Visual explanation / شرح بصري
Residual plots show whether errors are random; coefficient bars show signed effects. صور الأخطاء توضح إن كان النموذج منهجياً أم لا. Open `notebooks/01_Data_Understanding_and_EDA.ipynb` and `notebooks/04_Model_Interpretation.ipynb` for the actual figures and their interpretation.
