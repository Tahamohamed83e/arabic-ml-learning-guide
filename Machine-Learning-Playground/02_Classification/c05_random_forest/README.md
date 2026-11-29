# Random Forest — c05_random_forest

Bilingual educational project / مشروع تعليمي ثنائي اللغة. Algorithm names, Python functions and equations stay in English; Arabic explains the reasoning.

## 1. Project Overview / نظرة عامة
Random Forest averages many decorrelated decision trees grown on bootstrap samples.

الغابة العشوائية تتوسط العديد من الأشجار المبنية على عينات bootstrap. المشروع يطبق دورة عمل كاملة من فهم المشكلة إلى تفسير النموذج.

## 2. Learning Objectives / أهداف التعلّم
- Understand when and why `Random Forest` is appropriate.
- Perform EDA, cleaning, preprocessing and feature engineering without leakage.
- Build and tune a scikit-learn Pipeline and interpret the result.
- فهم متى تستخدم الخوارزمية، وكيف تحمي البيانات من التسريب، وكيف تقرأ النتائج بشكل ناقد.

## 3. Dataset Source / مصدر البيانات
- Dataset / البيانات: **OpenML: spambase (v1)**
- Downloaded from / مُنزّلة من: [https://www.openml.org/d/44](https://www.openml.org/d/44)
- Original source / المصدر الأصلي: [https://archive.ics.uci.edu/ml/datasets/spambase](https://archive.ics.uci.edu/ml/datasets/spambase)
- Rows × columns / الصفوف × الأعمدة: 4601 × 58
- Target / الهدف: Whether an email is spam, from word/frequency and character-frequency features.
- Acquisition / طريقة الجلب: `openml` via an openly accessible API (no Kaggle credentials used).

**Why this dataset / لماذا هذه البيانات؟** 57 numerical features and non-linear interactions; bagging is useful and feature importance has a clear email-filtering interpretation.

## 4. Problem Definition / تعريف المشكلة
Strong tabular classifier with lower variance than a single tree.

مصنّف قوي للبيانات الجدولية بتباين أقل من شجرة واحدة. الهدف في ملف البيانات يسمى `target` دائماً؛ في المشاريع غير المشرفة يُستخدم للتقييم الخارجي فقط.

## 5. EDA Summary / ملخص التحليل الاستكشافي
- Shape / الشكل: `[4601, 58]`
- Numerical features / خصائص رقمية: `['word_freq_make', 'word_freq_address', 'word_freq_all', 'word_freq_3d', 'word_freq_our', 'word_freq_over', 'word_freq_remove', 'word_freq_internet', 'word_freq_order', 'word_freq_mail', 'word_freq_receive', 'word_freq_will', 'word_freq_people', 'word_freq_report', 'word_freq_addresses', 'word_freq_free', 'word_freq_business', 'word_freq_email', 'word_freq_you', 'word_freq_credit', 'word_freq_your', 'word_freq_font', 'word_freq_000', 'word_freq_money', 'word_freq_hp', 'word_freq_hpl', 'word_freq_george', 'word_freq_650', 'word_freq_lab', 'word_freq_labs', 'word_freq_telnet', 'word_freq_857', 'word_freq_data', 'word_freq_415', 'word_freq_85', 'word_freq_technology', 'word_freq_1999', 'word_freq_parts', 'word_freq_pm', 'word_freq_direct', 'word_freq_cs', 'word_freq_meeting', 'word_freq_original', 'word_freq_project', 'word_freq_re', 'word_freq_edu', 'word_freq_table', 'word_freq_conference', 'char_freq_%3B', 'char_freq_%28', 'char_freq_%5B', 'char_freq_%21', 'char_freq_%24', 'char_freq_%23', 'capital_run_length_average', 'capital_run_length_longest', 'capital_run_length_total']`
- Categorical features / خصائص فئوية: `[]`
- Missing values / قيم مفقودة: `none`
- Duplicate rows / صفوف مكررة: `391`
- IQR outliers / قيم شاذة حسب IQR: `{'word_freq_make': 1053, 'word_freq_address': 898, 'word_freq_all': 338, 'word_freq_3d': 47, 'word_freq_our': 501, 'word_freq_over': 999, 'word_freq_remove': 807, 'word_freq_internet': 824, 'word_freq_order': 773, 'word_freq_mail': 852, 'word_freq_receive': 709, 'word_freq_will': 270, 'word_freq_people': 852, 'word_freq_report': 357, 'word_freq_addresses': 336, 'word_freq_free': 957, 'word_freq_business': 963, 'word_freq_email': 1038, 'word_freq_you': 75, 'word_freq_credit': 424, 'word_freq_your': 229, 'word_freq_font': 117, 'word_freq_000': 679, 'word_freq_money': 735, 'word_freq_hp': 1090, 'word_freq_hpl': 811, 'word_freq_george': 780, 'word_freq_650': 463, 'word_freq_lab': 372, 'word_freq_labs': 469, 'word_freq_telnet': 293, 'word_freq_857': 205, 'word_freq_data': 405, 'word_freq_415': 215, 'word_freq_85': 485, 'word_freq_technology': 599, 'word_freq_1999': 829, 'word_freq_parts': 83, 'word_freq_pm': 384, 'word_freq_direct': 453, 'word_freq_cs': 148, 'word_freq_meeting': 341, 'word_freq_original': 375, 'word_freq_project': 327, 'word_freq_re': 1001, 'word_freq_edu': 517, 'word_freq_table': 63, 'word_freq_conference': 203, 'char_freq_%3B': 790, 'char_freq_%28': 296, 'char_freq_%5B': 529, 'char_freq_%21': 411, 'char_freq_%24': 811, 'char_freq_%23': 750, 'capital_run_length_average': 363, 'capital_run_length_longest': 463, 'capital_run_length_total': 550}`
- Target / الهدف (categorical): `0: 2788, 1: 1813`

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
| `Accuracy` | 0.9457 |
| `Precision_weighted` | 0.9458 |
| `Recall_weighted` | 0.9457 |
| `F1_weighted` | 0.9455 |
| `Precision_positive` | 0.9484 |
| `Recall_positive` | 0.9118 |
| `F1_positive` | 0.9298 |
| `ROC_AUC` | 0.9824 |
| `PR_AUC` | 0.9782 |

**Best hyperparameters / أفضل معلمات:** `{"model__max_depth": null, "model__min_samples_leaf": 1, "model__n_estimators": 300}`
**Best CV score / أفضل نتيجة تحقق متبادل:** `0.9509`

Metrics are computed on untouched data after tuning. المقاييس محسوبة بعد الضبط على بيانات لم يُستخدم لها التدريب.
The confusion matrix shows which class is confused; ROC/PR curves show threshold behaviour. المصفوفة توضح نوع الخطأ بينما المنحنيات توضح العتبة.

## 10. Key Insights / رؤى رئيسية
- 57 numerical features and non-linear interactions; bagging is useful and feature importance has a clear email-filtering interpretation.
- Robust, small tuning effort, importances, handles nonlinearity.
- المعايير الجيدة لا تعني تلقائياً نموذجاً أفضل؛ راجع نوع الخطأ وتكلفته في المشكلة الحقيقية.

## 11. Limitations / القيود
- Large storage, slower prediction, importance biased to high-cardinality features.
- Dataset-specific limitations are documented in the source metadata.
- Using training-set accuracy as evidence; ignoring class weights with imbalance.

## 12. How to Run the Project / طريقة التشغيل
```powershell
cd 02_Classification\c05_random_forest
python src\data_loader.py
python src\preprocessing.py
python src\train.py
python src\evaluate.py
python src\visualization.py
jupyter notebook notebooks
```

## 13. References / مراجع
- [scikit-learn Random Forest](https://scikit-learn.org/stable/modules/ensemble.html#forest)
- [ESL Ch. 15](https://hastie.su.domains/ElemStatLearn/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [OpenML](https://www.openml.org/)

---

## Detailed Algorithm Education / شرح الخوارزمية بالتفصيل

1. **What is it? / ما هي؟**
   - EN: Random Forest averages many decorrelated decision trees grown on bootstrap samples.
   - AR: الغابة العشوائية تتوسط العديد من الأشجار المبنية على عينات bootstrap.
2. **What problem does it solve? / ما المشكلة التي تحلها؟**
   - EN: Strong tabular classifier with lower variance than a single tree.
   - AR: مصنّف قوي للبيانات الجدولية بتباين أقل من شجرة واحدة.
3. **Intuition / كيف تعمل حدسياً**
   - EN: Many imperfect trees voting together usually beat one perfect-looking tree; randomness at each split decorrelates them.
   - AR: أشجار ناقصة كثيرة تتصوت معاً أفضل من شجرة واحدة؛ العشوائية تقلل الارتباط بينها.
4. **Mathematical foundation / الأساس الرياضي**
   - EN: For classification, the prediction is the mode of tree predictions; bagging reduces variance by averaging.
   - AR: التصويت بالأغلبية؛ الـ bagging يقلل التباين بالمتوسط.
5. **Important equations / معادلات مهمة**
   - EN: Out-of-bag error ≈ test error, so it can be used without a separate validation set.
   - AR: خطأ الـ OOB يقترب من خطأ الاختبار ويمكن استخدامه.
6. **Important hyperparameters / معلمات مهمة**
   - EN: n_estimators, max_depth, min_samples_leaf, max_features, bootstrap.
   - AR: عدد الأشجار يزيد الاستقرار، وعمقها يضبط التفرط.
7. **How each hyperparameter affects the model / أثر كل معلمة**
   - EN: More trees → smoother predictions with diminishing returns; smaller max_features → more diversity.
   - AR: زيادة عدد الأشجار تحسّن الاستقرار حتى نقطة معينة.
8. **When to use it / متى تستخدمها**
   - EN: Reliable tabular baseline, nonlinear interactions, mixed features.
   - AR: خط أساس موثوق للبيانات الجدولية والتفاعلات غير الخطية.
9. **When to avoid it / متى تتجنبها**
   - EN: Need one explainable rule; extremely large models on edge devices.
   - AR: عند الحاجة لقاعدة واحدة مفهومة أو قيود ذاكرة شديدة.
10. **Assumptions / الافتراضات**
   - EN: Bootstrap samples are representative; enough features considered at each split.
   - AR: العينات ممثلة ويوجد تنوع كافٍ عند كل قسمة.
11. **Advantages / المزايا**
   - EN: Robust, small tuning effort, importances, handles nonlinearity.
   - AR: متين، سهل الضبط نسبياً، يعطي أهمية للخصائص.
12. **Disadvantages / العيوب**
   - EN: Large storage, slower prediction, importance biased to high-cardinality features.
   - AR: حجم كبير، تنبؤ أبطأ، وأهمية متحيزة لخصائص كثيرة المستويات.
13. **Computational complexity / التعقيد الحسابي**
   - EN: Training O(T · tree cost); prediction O(T · depth).
   - AR: التكلفة تتضاعف بعدد الأشجار T.
14. **Common mistakes / أخطاء شائعة**
   - EN: Using training-set accuracy as evidence; ignoring class weights with imbalance.
   - AR: الاستشهاد بدقة التدريب، وتجاهل أوزان الفئات عند عدم التوازن.
15. **Real-world applications / تطبيقات واقعية**
   - EN: Spam filtering (this project), credit scoring, ecology.
   - AR: تصفية البريد العشوائي، تقييم الائتمان، وعلم البيئة.

### Simple example / مثال بسيط

```python
from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1)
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
pipeline = models.build_supervised_pipeline("c05_random_forest", X_train) \
    if "classification" in {"regression", "classification"} \
    else models.build_unsupervised_pipeline("c05_random_forest", frame.drop(columns=["target"]))
print(type(pipeline.named_steps["model"]).__name__)
```

### Visual explanation / شرح بصري
The confusion matrix shows which class is confused; ROC/PR curves show threshold behaviour. المصفوفة توضح نوع الخطأ بينما المنحنيات توضح العتبة. Open `notebooks/01_Data_Understanding_and_EDA.ipynb` and `notebooks/04_Model_Interpretation.ipynb` for the actual figures and their interpretation.
