# Decision Tree — c04_decision_tree

Bilingual educational project / مشروع تعليمي ثنائي اللغة. Algorithm names, Python functions and equations stay in English; Arabic explains the reasoning.

## 1. Project Overview / نظرة عامة
A Decision Tree recursively splits the feature space into rectangles using simple rules.

شجرة القرار تقسم فضاء الخصائص بقواعد بسيطة بشكل متكرر. المشروع يطبق دورة عمل كاملة من فهم المشكلة إلى تفسير النموذج.

## 2. Learning Objectives / أهداف التعلّم
- Understand when and why `Decision Tree` is appropriate.
- Perform EDA, cleaning, preprocessing and feature engineering without leakage.
- Build and tune a scikit-learn Pipeline and interpret the result.
- فهم متى تستخدم الخوارزمية، وكيف تحمي البيانات من التسريب، وكيف تقرأ النتائج بشكل ناقد.

## 3. Dataset Source / مصدر البيانات
- Dataset / البيانات: **OpenML: car (v2)**
- Downloaded from / مُنزّلة من: [https://www.openml.org/d/40975](https://www.openml.org/d/40975)
- Rows × columns / الصفوف × الأعمدة: 1728 × 7
- Target / الهدف: Car acceptability class: unacceptable, acceptable, good or very good (binaryClass in OpenML).
- Acquisition / طريقة الجلب: `openml` via an openly accessible API (no Kaggle credentials used).

**Why this dataset / لماذا هذه البيانات؟** All-categorical attributes are natural for split-based trees; the printed tree is a genuinely interpretable rule set for students.

## 4. Problem Definition / تعريف المشكلة
Classification with human-readable rules and nonlinear boundaries.

تصنيف بقواعد قابلة للقراءة وحدود غير خطية. الهدف في ملف البيانات يسمى `target` دائماً؛ في المشاريع غير المشرفة يُستخدم للتقييم الخارجي فقط.

## 5. EDA Summary / ملخص التحليل الاستكشافي
- Shape / الشكل: `[1728, 7]`
- Numerical features / خصائص رقمية: `[]`
- Categorical features / خصائص فئوية: `['buying', 'maint', 'doors', 'persons', 'lug_boot', 'safety', 'target']`
- Missing values / قيم مفقودة: `none`
- Duplicate rows / صفوف مكررة: `0`
- IQR outliers / قيم شاذة حسب IQR: `{}`
- Target / الهدف (categorical): `P: 1210, N: 518`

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
| `Accuracy` | 0.9798 |
| `Precision_weighted` | 0.9797 |
| `Recall_weighted` | 0.9798 |
| `F1_weighted` | 0.9797 |
| `Precision_positive` | 0.9835 |
| `Recall_positive` | 0.9876 |
| `F1_positive` | 0.9856 |
| `ROC_AUC` | 0.9746 |
| `PR_AUC` | 0.9800 |

**Best hyperparameters / أفضل معلمات:** `{"model__max_depth": null, "model__min_samples_leaf": 1}`
**Best CV score / أفضل نتيجة تحقق متبادل:** `0.9862`

Metrics are computed on untouched data after tuning. المقاييس محسوبة بعد الضبط على بيانات لم يُستخدم لها التدريب.
The confusion matrix shows which class is confused; ROC/PR curves show threshold behaviour. المصفوفة توضح نوع الخطأ بينما المنحنيات توضح العتبة.

## 10. Key Insights / رؤى رئيسية
- All-categorical attributes are natural for split-based trees; the printed tree is a genuinely interpretable rule set for students.
- White-box, handles categorical data, no scaling needed.
- المعايير الجيدة لا تعني تلقائياً نموذجاً أفضل؛ راجع نوع الخطأ وتكلفته في المشكلة الحقيقية.

## 11. Limitations / القيود
- Overfits easily, unstable, piecewise-constant boundaries.
- Dataset-specific limitations are documented in the source metadata.
- Letting the tree grow unpruned; reading feature importance as causal effect.

## 12. How to Run the Project / طريقة التشغيل
```powershell
cd 02_Classification\c04_decision_tree
python src\data_loader.py
python src\preprocessing.py
python src\train.py
python src\evaluate.py
python src\visualization.py
jupyter notebook notebooks
```

## 13. References / مراجع
- [scikit-learn Decision Trees](https://scikit-learn.org/stable/modules/tree.html)
- [ISLP Ch. 8](https://www.statlearning.com/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [OpenML](https://www.openml.org/)

---

## Detailed Algorithm Education / شرح الخوارزمية بالتفصيل

1. **What is it? / ما هي؟**
   - EN: A Decision Tree recursively splits the feature space into rectangles using simple rules.
   - AR: شجرة القرار تقسم فضاء الخصائص بقواعد بسيطة بشكل متكرر.
2. **What problem does it solve? / ما المشكلة التي تحلها؟**
   - EN: Classification with human-readable rules and nonlinear boundaries.
   - AR: تصنيف بقواعد قابلة للقراءة وحدود غير خطية.
3. **Intuition / كيف تعمل حدسياً**
   - EN: Ask a sequence of yes/no questions like a game of '20 questions' until the leaf gives a class.
   - AR: سلسلة أسئلة نعم/لا تشبه لعبة «خمن من» حتى تصل إلى ورقة تحمل التصنيف.
4. **Mathematical foundation / الأساس الرياضي**
   - EN: Choose the split that most reduces impurity: Gini = 1-Σp_c², or entropy = -Σp_c log p_c.
   - AR: نختار القسمة التي تقلل الشواش أكثر؛ معيارا Gini و Entropy.
5. **Important equations / معادلات مهمة**
   - EN: Information gain = impurity(parent) - weighted impurity(children).
   - AR: الربح المعلوماتي = شواش الأب - المتوسط المرجح لشواش الأبناء.
6. **Important hyperparameters / معلمات مهمة**
   - EN: max_depth, min_samples_leaf, criterion, max_features, ccp_alpha.
   - AR: عمق الشجرة وأقل عينات في الورقة هما المفتاحان لمنع التفرط.
7. **How each hyperparameter affects the model / أثر كل معلمة**
   - EN: Deeper trees fit training data better but generalize worse; larger min_samples_leaf smooths the tree.
   - AR: العمق الكبير يقلل خطأ التدريب لكنه يضر بالتعميم.
8. **When to use it / متى تستخدمها**
   - EN: Need explained rules, mixed data types, little preprocessing.
   - AR: عند الحاجة لقواعد مفهومة وبيانات مختلطة ومعالجة بسيطة.
9. **When to avoid it / متى تتجنبها**
   - EN: Need maximum accuracy alone; data with many tiny categorical levels (bias).
   - AR: عند طلب أعلى دقة فقط أو كثرة الفئات ذات المستويات الصغيرة.
10. **Assumptions / الافتراضات**
   - EN: Axis-aligned splits are adequate; no need for smooth functions.
   - AR: افتراض أن القسومات المحورية تكفي.
11. **Advantages / المزايا**
   - EN: White-box, handles categorical data, no scaling needed.
   - AR: صندوق أبيض، يتعامل مع الفئات، ولا يحتاج تحجيماً.
12. **Disadvantages / العيوب**
   - EN: Overfits easily, unstable, piecewise-constant boundaries.
   - AR: يتفرط بسهولة ويتغير كثيراً بتغيير بسيط في البيانات.
13. **Computational complexity / التعقيد الحسابي**
   - EN: Training O(n p log² n) approximately; prediction O(depth).
   - AR: التدريب أسي تقريباً في العمق والتنبؤ سريع جداً.
14. **Common mistakes / أخطاء شائعة**
   - EN: Letting the tree grow unpruned; reading feature importance as causal effect.
   - AR: ترك الشجرة تنمو بلا تقليم، أو تفسير الأهمية كتأثير سببي.
15. **Real-world applications / تطبيقات واقعية**
   - EN: Car acceptability rules (this project), loan decisions, troubleshooting guides.
   - AR: قواعد قبول السيارات، قرارات القروض، وأدلة التشخيص.

### Simple example / مثال بسيط

```python
from sklearn.tree import DecisionTreeClassifier, export_text
clf = DecisionTreeClassifier(max_depth=4, min_samples_leaf=3)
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
pipeline = models.build_supervised_pipeline("c04_decision_tree", X_train) \
    if "classification" in {"regression", "classification"} \
    else models.build_unsupervised_pipeline("c04_decision_tree", frame.drop(columns=["target"]))
print(type(pipeline.named_steps["model"]).__name__)
```

### Visual explanation / شرح بصري
The confusion matrix shows which class is confused; ROC/PR curves show threshold behaviour. المصفوفة توضح نوع الخطأ بينما المنحنيات توضح العتبة. Open `notebooks/01_Data_Understanding_and_EDA.ipynb` and `notebooks/04_Model_Interpretation.ipynb` for the actual figures and their interpretation.
