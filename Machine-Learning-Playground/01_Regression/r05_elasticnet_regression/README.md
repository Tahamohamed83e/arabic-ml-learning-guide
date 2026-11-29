# ElasticNet Regression — r05_elasticnet_regression

Bilingual educational project / مشروع تعليمي ثنائي اللغة. Algorithm names, Python functions and equations stay in English; Arabic explains the reasoning.

## 1. Project Overview / نظرة عامة
ElasticNet combines L1 and L2 penalties: λ[(1-α)/2 ‖w‖² + α‖w‖₁].

ElasticNet يجمع عقوبتي L1 وL2 بنسبة يحددها l1_ratio. المشروع يطبق دورة عمل كاملة من فهم المشكلة إلى تفسير النموذج.

## 2. Learning Objectives / أهداف التعلّم
- Understand when and why `ElasticNet Regression` is appropriate.
- Perform EDA, cleaning, preprocessing and feature engineering without leakage.
- Build and tune a scikit-learn Pipeline and interpret the result.
- فهم متى تستخدم الخوارزمية، وكيف تحمي البيانات من التسريب، وكيف تقرأ النتائج بشكل ناقد.

## 3. Dataset Source / مصدر البيانات
- Dataset / البيانات: **OpenML: wine-quality-red (v1)**
- Downloaded from / مُنزّلة من: [https://www.openml.org/d/336](https://www.openml.org/d/336)
- Rows × columns / الصفوف × الأعمدة: 1599 × 12
- Target / الهدف: Sensory quality score of red wine, integer 3-8 (categorical in OpenML, converted to numeric here).
- Acquisition / طريقة الجلب: `openml` via an openly accessible API (no Kaggle credentials used).

**Why this dataset / لماذا هذه البيانات؟** Eleven physicochemical measurements with moderate redundancy; the L1/L2 mix is a practical compromise for correlated predictors.

## 4. Problem Definition / تعريف المشكلة
Get sparse selection while keeping correlated groups together.

يحصل على تناثر مع الحفاظ على المجموعات المرتبطة. الهدف في ملف البيانات يسمى `target` دائماً؛ في المشاريع غير المشرفة يُستخدم للتقييم الخارجي فقط.

## 5. EDA Summary / ملخص التحليل الاستكشافي
- Shape / الشكل: `[1599, 12]`
- Numerical features / خصائص رقمية: `['fixed_acidity', 'volatile_acidity', 'citric_acid', 'residual_sugar', 'chlorides', 'free_sulfur_dioxide', 'total_sulfur_dioxide', 'density', 'pH', 'sulphates', 'alcohol']`
- Categorical features / خصائص فئوية: `[]`
- Missing values / قيم مفقودة: `none`
- Duplicate rows / صفوف مكررة: `240`
- IQR outliers / قيم شاذة حسب IQR: `{'fixed_acidity': 49, 'volatile_acidity': 19, 'citric_acid': 1, 'residual_sugar': 155, 'chlorides': 112, 'free_sulfur_dioxide': 30, 'total_sulfur_dioxide': 55, 'density': 45, 'pH': 35, 'sulphates': 59, 'alcohol': 13}`
- Target / الهدف (categorical): `5.0: 681, 6.0: 638, 7.0: 199, 4.0: 53, 8.0: 18, 3.0: 10`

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
| `MAE` | 0.5072 |
| `MSE` | 0.3928 |
| `RMSE` | 0.6267 |
| `R2` | 0.3990 |
| `Adjusted_R2` | 0.3775 |
| `n_samples` | 320 |
| `n_features` | 11 |

**Best hyperparameters / أفضل معلمات:** `{"model__alpha": 0.01, "model__l1_ratio": 0.8}`
**Best CV score / أفضل نتيجة تحقق متبادل:** `-0.6604`

Metrics are computed on untouched data after tuning. المقاييس محسوبة بعد الضبط على بيانات لم يُستخدم لها التدريب.
Residual plots show whether errors are random; coefficient bars show signed effects. صور الأخطاء توضح إن كان النموذج منهجياً أم لا.

## 10. Key Insights / رؤى رئيسية
- Eleven physicochemical measurements with moderate redundancy; the L1/L2 mix is a practical compromise for correlated predictors.
- Stable grouped selection; tunable balance.
- المعايير الجيدة لا تعني تلقائياً نموذجاً أفضل؛ راجع نوع الخطأ وتكلفته في المشكلة الحقيقية.

## 11. Limitations / القيود
- Two hyperparameters; coefficients biased like other penalties.
- Dataset-specific limitations are documented in the source metadata.
- Grid-searching alpha without l1_ratio (or vice versa); skipping scaling.

## 12. How to Run the Project / طريقة التشغيل
```powershell
cd 01_Regression\r05_elasticnet_regression
python src\data_loader.py
python src\preprocessing.py
python src\train.py
python src\evaluate.py
python src\visualization.py
jupyter notebook notebooks
```

## 13. References / مراجع
- [scikit-learn ElasticNet](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ElasticNet.html)
- [ISLP Ch. 6](https://www.statlearning.com/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [OpenML](https://www.openml.org/)

---

## Detailed Algorithm Education / شرح الخوارزمية بالتفصيل

1. **What is it? / ما هي؟**
   - EN: ElasticNet combines L1 and L2 penalties: λ[(1-α)/2 ‖w‖² + α‖w‖₁].
   - AR: ElasticNet يجمع عقوبتي L1 وL2 بنسبة يحددها l1_ratio.
2. **What problem does it solve? / ما المشكلة التي تحلها؟**
   - EN: Get sparse selection while keeping correlated groups together.
   - AR: يحصل على تناثر مع الحفاظ على المجموعات المرتبطة.
3. **Intuition / كيف تعمل حدسياً**
   - EN: Lasso selects one of a correlated pair; the L2 part encourages the pair to share the credit.
   - AR: Lasso قد يختار واحداً من زوج مرتبط؛ جزء L2 يجعلهما يتقاسمان التأثير.
4. **Mathematical foundation / الأساس الرياضي**
   - EN: The penalty interpolates between Ridge (l1_ratio=0) and Lasso (l1_ratio=1).
   - AR: العقوبة تتدرّج بين Ridge و Lasso حسب l1_ratio.
5. **Important equations / معادلات مهمة**
   - EN: min_w ‖y-Xw‖² + λ[(1-α)/2 Σwⱼ² + α Σ|wⱼ|], α ∈ [0,1].
   - AR: α هنا هي l1_ratio في scikit-learn؛ λ هي alpha.
6. **Important hyperparameters / معلمات مهمة**
   - EN: alpha (overall strength), l1_ratio (mix), max_iter.
   - AR: alpha يقوي العقوبة عموماً، و l1_ratio يحدد نسبة L1.
7. **How each hyperparameter affects the model / أثر كل معلمة**
   - EN: l1_ratio→1 behaves like Lasso; →0 like Ridge; alpha controls total shrinkage.
   - AR: القيام بزيادة l1_ratio يقرب من Lasso، وتقليله يقرب من Ridge.
8. **When to use it / متى تستخدمها**
   - EN: Correlated predictors when you still want some sparsity.
   - AR: خصائص مرتبطة مع رغبة في تقليل العدد دون حذف مجموعة كاملة.
9. **When to avoid it / متى تتجنبها**
   - EN: Very small datasets where a two-parameter grid is noisy.
   - AR: البيانات الصغيرة جداً حيث يصبح ضبط معلمتين غير مستقر.
10. **Assumptions / الافتراضات**
   - EN: Linear model, standardized features, correlated groups are plausible.
   - AR: خطية، تحجيم، ووجود مجموعات مرتبطة منطقياً.
11. **Advantages / المزايا**
   - EN: Stable grouped selection; tunable balance.
   - AR: اختيار مستقر للمجموعات وتوازن قابل للضبط.
12. **Disadvantages / العيوب**
   - EN: Two hyperparameters; coefficients biased like other penalties.
   - AR: معلمتان للضبط وانحياز مشترك مع بقية العقوبات.
13. **Computational complexity / التعقيد الحسابي**
   - EN: Coordinate descent, similar to Lasso with an extra quadratic term.
   - AR: مشابه لـ Lasso مع حد تربيعي إضافي.
14. **Common mistakes / أخطاء شائعة**
   - EN: Grid-searching alpha without l1_ratio (or vice versa); skipping scaling.
   - AR: ضبط alpha دون l1_ratio أو العكس، وتجاهل التحجيم.
15. **Real-world applications / تطبيقات واقعية**
   - EN: Wine quality from physicochemical tests (this project), finance factors.
   - AR: جودة النبيذ من قياسات كيميائية، وعوامل مالية.

### Simple example / مثال بسيط

```python
from sklearn.linear_model import ElasticNet
model = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000)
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
pipeline = models.build_supervised_pipeline("r05_elasticnet_regression", X_train) \
    if "regression" in {"regression", "classification"} \
    else models.build_unsupervised_pipeline("r05_elasticnet_regression", frame.drop(columns=["target"]))
print(type(pipeline.named_steps["model"]).__name__)
```

### Visual explanation / شرح بصري
Residual plots show whether errors are random; coefficient bars show signed effects. صور الأخطاء توضح إن كان النموذج منهجياً أم لا. Open `notebooks/01_Data_Understanding_and_EDA.ipynb` and `notebooks/04_Model_Interpretation.ipynb` for the actual figures and their interpretation.
