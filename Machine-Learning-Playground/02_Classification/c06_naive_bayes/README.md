# Naive Bayes — c06_naive_bayes

Bilingual educational project / مشروع تعليمي ثنائي اللغة. Algorithm names, Python functions and equations stay in English; Arabic explains the reasoning.

## 1. Project Overview / نظرة عامة
Naive Bayes applies Bayes' theorem assuming features are conditionally independent given the class.

Naive Bayes يطبق مبرهنة بايز بافتراض استقلال الخصائص مشروطاً بالفئة. المشروع يطبق دورة عمل كاملة من فهم المشكلة إلى تفسير النموذج.

## 2. Learning Objectives / أهداف التعلّم
- Understand when and why `Naive Bayes` is appropriate.
- Perform EDA, cleaning, preprocessing and feature engineering without leakage.
- Build and tune a scikit-learn Pipeline and interpret the result.
- فهم متى تستخدم الخوارزمية، وكيف تحمي البيانات من التسريب، وكيف تقرأ النتائج بشكل ناقد.

## 3. Dataset Source / مصدر البيانات
- Dataset / البيانات: **OpenML: vote (v1)**
- Downloaded from / مُنزّلة من: [https://www.openml.org/d/116](https://www.openml.org/d/116)
- Original source / المصدر الأصلي: [https://archive.ics.uci.edu/ml/datasets/congressional+voting+records](https://archive.ics.uci.edu/ml/datasets/congressional+voting+records)
- Rows × columns / الصفوف × الأعمدة: 435 × 17
- Target / الهدف: US congressional voting record: democrat or republican.
- Acquisition / طريقة الجلب: `openml` via an openly accessible API (no Kaggle credentials used).

**Why this dataset / لماذا هذه البيانات؟** The dataset is mostly binary categorical, matching the categorical Bernoulli/binomial Naive Bayes formulation and showing conditional-independence errors honestly.

## 4. Problem Definition / تعريف المشكلة
Fast classification from categorical indicators or word counts.

تصنيف سريع من مؤشرات فئوية أو عدد الكلمات. الهدف في ملف البيانات يسمى `target` دائماً؛ في المشاريع غير المشرفة يُستخدم للتقييم الخارجي فقط.

## 5. EDA Summary / ملخص التحليل الاستكشافي
- Shape / الشكل: `[435, 17]`
- Numerical features / خصائص رقمية: `[]`
- Categorical features / خصائص فئوية: `['handicapped-infants', 'water-project-cost-sharing', 'adoption-of-the-budget-resolution', 'physician-fee-freeze', 'el-salvador-aid', 'religious-groups-in-schools', 'anti-satellite-test-ban', 'aid-to-nicaraguan-contras', 'mx-missile', 'immigration', 'synfuels-corporation-cutback', 'education-spending', 'superfund-right-to-sue', 'crime', 'duty-free-exports', 'export-administration-act-south-africa', 'target']`
- Missing values / قيم مفقودة: `{'handicapped-infants': 12, 'water-project-cost-sharing': 48, 'adoption-of-the-budget-resolution': 11, 'physician-fee-freeze': 11, 'el-salvador-aid': 15, 'religious-groups-in-schools': 11, 'anti-satellite-test-ban': 14, 'aid-to-nicaraguan-contras': 15, 'mx-missile': 22, 'immigration': 7, 'synfuels-corporation-cutback': 21, 'education-spending': 31, 'superfund-right-to-sue': 25, 'crime': 17, 'duty-free-exports': 28, 'export-administration-act-south-africa': 104}`
- Duplicate rows / صفوف مكررة: `93`
- IQR outliers / قيم شاذة حسب IQR: `{}`
- Target / الهدف (categorical): `democrat: 267, republican: 168`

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
| `Accuracy` | 0.9540 |
| `Precision_weighted` | 0.9540 |
| `Recall_weighted` | 0.9540 |
| `F1_weighted` | 0.9540 |
| `Precision_positive` | 0.9412 |
| `Recall_positive` | 0.9412 |
| `F1_positive` | 0.9412 |
| `ROC_AUC` | 0.9745 |
| `PR_AUC` | 0.9422 |

**Best hyperparameters / أفضل معلمات:** `{"model__alpha": 0.1, "model__fit_prior": true}`
**Best CV score / أفضل نتيجة تحقق متبادل:** `0.8887`

Metrics are computed on untouched data after tuning. المقاييس محسوبة بعد الضبط على بيانات لم يُستخدم لها التدريب.
The confusion matrix shows which class is confused; ROC/PR curves show threshold behaviour. المصفوفة توضح نوع الخطأ بينما المنحنيات توضح العتبة.

## 10. Key Insights / رؤى رئيسية
- The dataset is mostly binary categorical, matching the categorical Bernoulli/binomial Naive Bayes formulation and showing conditional-independence errors honestly.
- Very fast, little data, simple, works well for text.
- المعايير الجيدة لا تعني تلقائياً نموذجاً أفضل؛ راجع نوع الخطأ وتكلفته في المشكلة الحقيقية.

## 11. Limitations / القيود
- Overconfident probabilities, independence violation.
- Dataset-specific limitations are documented in the source metadata.
- Using Gaussian NB on one-hot indicators without reason; reporting probabilities as calibrated.

## 12. How to Run the Project / طريقة التشغيل
```powershell
cd 02_Classification\c06_naive_bayes
python src\data_loader.py
python src\preprocessing.py
python src\train.py
python src\evaluate.py
python src\visualization.py
jupyter notebook notebooks
```

## 13. References / مراجع
- [scikit-learn Naive Bayes](https://scikit-learn.org/stable/modules/naive_bayes.html)
- [ESL Ch. 6.6](https://hastie.su.domains/ElemStatLearn/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [OpenML](https://www.openml.org/)

---

## Detailed Algorithm Education / شرح الخوارزمية بالتفصيل

1. **What is it? / ما هي؟**
   - EN: Naive Bayes applies Bayes' theorem assuming features are conditionally independent given the class.
   - AR: Naive Bayes يطبق مبرهنة بايز بافتراض استقلال الخصائص مشروطاً بالفئة.
2. **What problem does it solve? / ما المشكلة التي تحلها؟**
   - EN: Fast classification from categorical indicators or word counts.
   - AR: تصنيف سريع من مؤشرات فئوية أو عدد الكلمات.
3. **Intuition / كيف تعمل حدسياً**
   - EN: Multiply evidence from each feature as if they were independent; the naive assumption is wrong but often works surprisingly well.
   - AR: نضرب أدلةكل خاصية كأنها مستقلة؛ الافتراض «ساذج» لكنه يعمل غالباً.
4. **Mathematical foundation / الأساس الرياضي**
   - EN: P(c|x) ∝ P(c) Πⱼ P(xⱼ|c); predict the class maximizing this score.
   - AR: نختار الفئة التي تعظّم احتمالها المُحدَّث بضرب الاحتمالات الشرطية.
5. **Important equations / معادلات مهمة**
   - EN: Bernoulli NB models binary presence; Multinomial NB counts; Laplace smoothing (alpha) avoids zero probabilities.
   - AR: Bernoulli للتواجد/الغياب، Multinomial للعدّ، و alpha يمنع احتمالاً صفراً.
6. **Important hyperparameters / معلمات مهمة**
   - EN: alpha, fit_prior, class_prior, binarize.
   - AR: alpha التنعيم؛ fit_prior يحدد استخدام توزيع الفئات من البيانات.
7. **How each hyperparameter affects the model / أثر كل معلمة**
   - EN: Larger alpha → stronger smoothing and more uniform likelihoods.
   - AR: alpha الأكبر يجعل الاحتمالات أكثر تجانساً وأقل ثقة.
8. **When to use it / متى تستخدمها**
   - EN: Text word indicators, voting records, small data, very low-latency needs.
   - AR: كلمات النصوص، سجلات التصويت، البيانات الصغيرة، والمتطلبات السريعة.
9. **When to avoid it / متى تتجنبها**
   - EN: Strongly dependent features; need well-calibrated probabilities.
   - AR: عند ارتباط الخصائص بقوة أو الحاجة لاحتمالات دقيقة.
10. **Assumptions / الافتراضات**
   - EN: Conditional independence; feature likelihood form matches the variant used.
   - AR: الاستقلال الشرطي، وملاءمة شكل الاحتمال للنسخة المستخدمة.
11. **Advantages / المزايا**
   - EN: Very fast, little data, simple, works well for text.
   - AR: سريع جداً، يحتاج بيانات قليلة، ومناسب للنصوص.
12. **Disadvantages / العيوب**
   - EN: Overconfident probabilities, independence violation.
   - AR: احتمالاته مبالغ فيها وقد يخالف الواقع الاستقلال.
13. **Computational complexity / التعقيد الحسابي**
   - EN: Training O(n p); prediction O(p) per sample.
   - AR: خطي في العينات والخصائص.
14. **Common mistakes / أخطاء شائعة**
   - EN: Using Gaussian NB on one-hot indicators without reason; reporting probabilities as calibrated.
   - AR: استخدام Gaussian NB على مؤشرات one-hot دون مبرر، أو التعامل مع الاحتمالات كمعايرة.
15. **Real-world applications / تطبيقات واقعية**
   - EN: Voting records (this project), spam word filters, sentiment baselines.
   - AR: سجلات التصويت، مرشحات كلمات البريد، ومشاعر النصوص كخط أساس.

### Simple example / مثال بسيط

```python
from sklearn.naive_bayes import BernoulliNB
nb = BernoulliNB(alpha=0.5, fit_prior=True)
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
pipeline = models.build_supervised_pipeline("c06_naive_bayes", X_train) \
    if "classification" in {"regression", "classification"} \
    else models.build_unsupervised_pipeline("c06_naive_bayes", frame.drop(columns=["target"]))
print(type(pipeline.named_steps["model"]).__name__)
```

### Visual explanation / شرح بصري
The confusion matrix shows which class is confused; ROC/PR curves show threshold behaviour. المصفوفة توضح نوع الخطأ بينما المنحنيات توضح العتبة. Open `notebooks/01_Data_Understanding_and_EDA.ipynb` and `notebooks/04_Model_Interpretation.ipynb` for the actual figures and their interpretation.
