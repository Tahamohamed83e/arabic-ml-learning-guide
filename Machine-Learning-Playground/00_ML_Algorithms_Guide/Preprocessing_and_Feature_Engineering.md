# Preprocessing & Feature Engineering / المعالجة المسبقة وهندسة الخصائص

Most real datasets are messy. The order of operations matters more than the individual functions. الترتيب الصحيح يمنع تسريب البيانات (data leakage).

## The non-negotiable order / الترتيب الإلزامي

1. Split into train/test (stratified for classification).
2. Inspect the **training set only** to choose imputation values, encoders, scaling parameters and feature engineering rules.
3. Fit transformers on training folds (inside CV) and apply them to validation/test.
4. Tune hyperparameters through the full Pipeline.

```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features),
])
model_pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
```

Why `handle_unknown="ignore"`? A category present only in the test set must not crash prediction; it becomes all-zero indicators. لماذا؟ لأن الفئة غير المتوقعة في الاختبار لا يجب أن تُفشل النموذج.

## Missing values / القيم المفقودة

- Numeric: median imputation is robust to skew/outliers (`SimpleImputer(strategy="median")`).
- Categorical: most frequent, or an explicit `"Missing"` category when missingness itself is informative.
- Never drop rows automatically before exploring: first ask *why* values are missing.

## Scaling / التحجيم

| Need scaling? | Algorithms |
|---|---|
| Yes | KNN, SVM, PCA, t-SNE, UMAP, K-Means, DBSCAN, Hierarchical, Ridge/Lasso/ElasticNet, Logistic Regression |
| Not required (monotonic invariance) | Decision Tree, Random Forest, Gradient Boosting |

- `StandardScaler`: mean 0, std 1 — good for roughly Gaussian features.
- `RobustScaler`: median/IQR — better when outliers are real and should not dominate.
- Fit on training folds only. A scaler fitted on the full dataset leaks test distribution into training.

## Encoding / ترميز الفئات

- Nominal categories (city, gender, car type): `OneHotEncoder`.
- Ordered categories with true magnitude (education level, size S<M<L): `OrdinalEncoder` can be justified, but it imposes an order the model must be able to use.
- High-cardinality features: consider frequency/min-frequency grouping. In `auto93`, `Manufacturer` has ~30 levels; one-hot is still acceptable for 93 rows but would be risky at larger scale.
- Target encoding is powerful but easy to leak; not used in this repository.

## Outliers / القيم الشاذة

- Detect with IQR rule and boxplots, not only by eyeballing z-scores.
- Decide whether an outlier is a data error (fix/remove) or a real extreme value (keep; use RobustScaler or a robust model).
- Do not remove outliers before the split using full-dataset statistics; that leaks test information.

## Feature engineering / هندسة الخصائص

Deterministic row-wise transformations are safest:

- `rooms_per_person = AveRooms / AveBedrms` (California housing)
- `horsepower_per_weight = Horsepower / Weight` (auto93)
- `weight / height²` (body fat)
- `log1p(word_frequency)` for long-tailed counts (spam)

Rules that learn from data (binning quantiles, selecting top-K features, target-based encoding) must be fitted inside the Pipeline on training folds.

## Unsupervised workflows / مسارات التعلم غير المشرف

There is no target and no stratification. The pipeline is usually `preprocessor -> model`, and the preprocessor is fitted on the same data passed to `fit`. Scaling is even more critical because distance defines the structure. Labels, if available, are used only afterwards to describe clusters or colour a plot.

## Common leakage mistakes / أخطاء شائعة

- Fitting `StandardScaler`/`OneHotEncoder` before `train_test_split`.
- Selecting features by full-dataset correlation.
- Tuning thresholds on the test set.
- Using the test set for early stopping or hyperparameter choice.
- Reporting test metrics for the model configuration chosen because of that same test score.
