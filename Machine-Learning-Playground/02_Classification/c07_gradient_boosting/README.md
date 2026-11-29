# Gradient Boosting — c07_gradient_boosting

Bilingual educational project / مشروع تعليمي ثنائي اللغة. Algorithm names, Python functions and equations stay in English; Arabic explains the reasoning.

## 1. Project Overview / نظرة عامة
Gradient Boosting builds trees sequentially, each fitting the residual errors of the ensemble so far.

Gradient Boosting يبني أشجاراً متتالية، كل منها يتعلم أخطاء المجموعة السابقة. المشروع يطبق دورة عمل كاملة من فهم المشكلة إلى تفسير النموذج.

## 2. Learning Objectives / أهداف التعلّم
- Understand when and why `Gradient Boosting` is appropriate.
- Perform EDA, cleaning, preprocessing and feature engineering without leakage.
- Build and tune a scikit-learn Pipeline and interpret the result.
- فهم متى تستخدم الخوارزمية، وكيف تحمي البيانات من التسريب، وكيف تقرأ النتائج بشكل ناقد.

## 3. Dataset Source / مصدر البيانات
- Dataset / البيانات: **OpenML: credit-g (v1)**
- Downloaded from / مُنزّلة من: [https://www.openml.org/d/31](https://www.openml.org/d/31)
- Original source / المصدر الأصلي: [https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data)](https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data))
- Rows × columns / الصفوف × الأعمدة: 1000 × 21
- Target / الهدف: Whether a German credit applicant is classified as good or bad risk.
- Acquisition / طريقة الجلب: `openml` via an openly accessible API (no Kaggle credentials used).

**Why this dataset / لماذا هذه البيانات؟** Mixed numerical/categorical features, moderate size (1,000 rows) and asymmetric error costs make boosting plus PR-AUC a realistic case study.

## 4. Problem Definition / تعريف المشكلة
High-accuracy tabular classification with complex nonlinear interactions.

تصنيف جدولي عالي الدقة بتفاعلات غير خطية معقدة. الهدف في ملف البيانات يسمى `target` دائماً؛ في المشاريع غير المشرفة يُستخدم للتقييم الخارجي فقط.

## 5. EDA Summary / ملخص التحليل الاستكشافي
- Shape / الشكل: `[1000, 21]`
- Numerical features / خصائص رقمية: `['duration', 'credit_amount', 'installment_commitment', 'residence_since', 'age', 'existing_credits', 'num_dependents']`
- Categorical features / خصائص فئوية: `['checking_status', 'credit_history', 'purpose', 'savings_status', 'employment', 'personal_status', 'other_parties', 'property_magnitude', 'other_payment_plans', 'housing', 'job', 'own_telephone', 'foreign_worker', 'target']`
- Missing values / قيم مفقودة: `none`
- Duplicate rows / صفوف مكررة: `0`
- IQR outliers / قيم شاذة حسب IQR: `{'duration': 70, 'credit_amount': 72, 'installment_commitment': 0, 'residence_since': 0, 'age': 23, 'existing_credits': 6, 'num_dependents': 155}`
- Target / الهدف (categorical): `good: 700, bad: 300`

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
| `Accuracy` | 0.7600 |
| `Precision_weighted` | 0.7522 |
| `Recall_weighted` | 0.7600 |
| `F1_weighted` | 0.7548 |
| `Precision_positive` | 0.8108 |
| `Recall_positive` | 0.8571 |
| `F1_positive` | 0.8333 |
| `ROC_AUC` | 0.7495 |
| `PR_AUC` | 0.8552 |

**Best hyperparameters / أفضل معلمات:** `{"model__learning_rate": 0.1, "model__max_depth": 3, "model__n_estimators": 200}`
**Best CV score / أفضل نتيجة تحقق متبادل:** `0.7390`

Metrics are computed on untouched data after tuning. المقاييس محسوبة بعد الضبط على بيانات لم يُستخدم لها التدريب.
The confusion matrix shows which class is confused; ROC/PR curves show threshold behaviour. المصفوفة توضح نوع الخطأ بينما المنحنيات توضح العتبة.

## 10. Key Insights / رؤى رئيسية
- Mixed numerical/categorical features, moderate size (1,000 rows) and asymmetric error costs make boosting plus PR-AUC a realistic case study.
- Excellent tabular accuracy, flexible loss functions.
- المعايير الجيدة لا تعني تلقائياً نموذجاً أفضل؛ راجع نوع الخطأ وتكلفته في المشكلة الحقيقية.

## 11. Limitations / القيود
- Sensitive to hyperparameters, slower training, less interpretable.
- Dataset-specific limitations are documented in the source metadata.
- High learning_rate without early validation; using accuracy with imbalanced classes.

## 12. How to Run the Project / طريقة التشغيل
```powershell
cd 02_Classification\c07_gradient_boosting
python src\data_loader.py
python src\preprocessing.py
python src\train.py
python src\evaluate.py
python src\visualization.py
jupyter notebook notebooks
```

## 13. References / مراجع
- [scikit-learn Gradient Boosting](https://scikit-learn.org/stable/modules/ensemble.html#gradient-boosting)
- [ESL Ch. 10](https://hastie.su.domains/ElemStatLearn/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [OpenML](https://www.openml.org/)

---

## Detailed Algorithm Education / شرح الخوارزمية بالتفصيل

1. **What is it? / ما هي؟**
   - EN: Gradient Boosting builds trees sequentially, each fitting the residual errors of the ensemble so far.
   - AR: Gradient Boosting يبني أشجاراً متتالية، كل منها يتعلم أخطاء المجموعة السابقة.
2. **What problem does it solve? / ما المشكلة التي تحلها؟**
   - EN: High-accuracy tabular classification with complex nonlinear interactions.
   - AR: تصنيف جدولي عالي الدقة بتفاعلات غير خطية معقدة.
3. **Intuition / كيف تعمل حدسياً**
   - EN: Instead of one perfect tree, write a team of weak learners; each new member specializes in what the team still gets wrong.
   - AR: بدل شجرة كاملة، فريق من المتعلمين الضعفاء؛ كل عضو يتخصص في أخطاء الفريق.
4. **Mathematical foundation / الأساس الرياضي**
   - EN: F_m(x) = F_{m-1}(x) + η h_m(x), where h_m is fitted to the negative gradient of the loss.
   - AR: كل مرحلة تضيف دالة ضعيفة مضروبة بمعدل التعلم η.
5. **Important equations / معادلات مهمة**
   - EN: Logistic loss: -[y log p + (1-y) log(1-p)]; η (learning_rate) controls step size.
   - AR: خسارة لوجستية؛ ومعدل التعلم يحدد حجم الخطوة.
6. **Important hyperparameters / معلمات مهمة**
   - EN: n_estimators, learning_rate, max_depth, subsample, min_samples_leaf.
   - AR: عدد المراحل ومعدل التعلم وعمق الأشجار أهم المعلمات.
7. **How each hyperparameter affects the model / أثر كل معلمة**
   - EN: More estimators + high learning rate can overfit; deeper trees capture interactions but increase variance.
   - AR: المراحل الكثيرة مع معدل كبير تفرط؛ الأشجار العميقة تلتقط تفاعلات لكنها تزيد التباين.
8. **When to use it / متى تستخدمها**
   - EN: Structured business data when accuracy matters and tuning budget exists.
   - AR: بيانات الأعمال المنظمة عندما تكون الدقة مهمة ويوجد وقت للضبط.
9. **When to avoid it / متى تتجنبها**
   - EN: Tiny datasets, strict training time, or need a simple white-box model.
   - AR: البيانات الصغيرة جداً أو قيود الوقت أو الحاجة لنموذج أبيض.
10. **Assumptions / الافتراضات**
   - EN: Weak learners additively improve the loss; validation data is representative.
   - AR: المتعلمون الضعفاء يحسنون الخسارة تراكمياً، والبيانات ممثلة.
11. **Advantages / المزايا**
   - EN: Excellent tabular accuracy, flexible loss functions.
   - AR: دقة ممتازة على البيانات الجدولية ومرونة في دوال الخسارة.
12. **Disadvantages / العيوب**
   - EN: Sensitive to hyperparameters, slower training, less interpretable.
   - AR: حساس للضبط، تدريب أبطأ، وأقل قابلية للتفسير.
13. **Computational complexity / التعقيد الحسابي**
   - EN: O(M · tree cost), sequential (hard to parallelize across stages).
   - AR: يتناسب مع عدد المراحل M ولا يتوازى بسهولة بينها.
14. **Common mistakes / أخطاء شائعة**
   - EN: High learning_rate without early validation; using accuracy with imbalanced classes.
   - AR: معدل تعلم عالٍ بلا تحقق مبكر، أو استخدام accuracy مع عدم توازن.
15. **Real-world applications / تطبيقات واقعية**
   - EN: Credit risk (this project), churn, search ranking.
   - AR: مخاطر الائتمان، التنبؤ بالتسرب، وترتيب نتائج البحث.

### Simple example / مثال بسيط

```python
from sklearn.ensemble import GradientBoostingClassifier
model = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=2)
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
pipeline = models.build_supervised_pipeline("c07_gradient_boosting", X_train) \
    if "classification" in {"regression", "classification"} \
    else models.build_unsupervised_pipeline("c07_gradient_boosting", frame.drop(columns=["target"]))
print(type(pipeline.named_steps["model"]).__name__)
```

### Visual explanation / شرح بصري
The confusion matrix shows which class is confused; ROC/PR curves show threshold behaviour. المصفوفة توضح نوع الخطأ بينما المنحنيات توضح العتبة. Open `notebooks/01_Data_Understanding_and_EDA.ipynb` and `notebooks/04_Model_Interpretation.ipynb` for the actual figures and their interpretation.
