# t-SNE — d02_tsne

Bilingual educational project / مشروع تعليمي ثنائي اللغة. Algorithm names, Python functions and equations stay in English; Arabic explains the reasoning.

## 1. Project Overview / نظرة عامة
t-SNE converts pairwise distances into neighbour probabilities and minimizes KL divergence between original and embedded similarities.

t-SNE يحوّل المسافات إلى احتمالات جوار ويقلل انحراف KL بين التشابه الأصلي والمُخفّض. المشروع يطبق دورة عمل كاملة من فهم المشكلة إلى تفسير النموذج.

## 2. Learning Objectives / أهداف التعلّم
- Understand when and why `t-SNE` is appropriate.
- Perform EDA, cleaning, preprocessing and feature engineering without leakage.
- Build and tune a scikit-learn Pipeline and interpret the result.
- فهم متى تستخدم الخوارزمية، وكيف تحمي البيانات من التسريب، وكيف تقرأ النتائج بشكل ناقد.

## 3. Dataset Source / مصدر البيانات
- Dataset / البيانات: **OpenML: pendigits (v1)**
- Downloaded from / مُنزّلة من: [https://www.openml.org/d/32](https://www.openml.org/d/32)
- Original source / المصدر الأصلي: [https://archive.ics.uci.edu/ml/datasets/optical+recognition+of+handwritten+digits](https://archive.ics.uci.edu/ml/datasets/optical+recognition+of+handwritten+digits)
- Rows × columns / الصفوف × الأعمدة: 4000 × 17
- Target / الهدف: Pen-digit class (0-9), used for visual assessment only.
- Acquisition / طريقة الجلب: `openml` via an openly accessible API (no Kaggle credentials used).

**Why this dataset / لماذا هذه البيانات؟** 16 stroke coordinates from handwritten digits; t-SNE's local-neighbourhood focus and perplexity trade-off are visible in the projection.

## 4. Problem Definition / تعريف المشكلة
Visualize local structure of high-dimensional data in 2D/3D.

تصوير البنية المحلية للبيانات عالية الأبعاد في بعدين أو ثلاثة. الهدف في ملف البيانات يسمى `target` دائماً؛ في المشاريع غير المشرفة يُستخدم للتقييم الخارجي فقط.

## 5. EDA Summary / ملخص التحليل الاستكشافي
- Shape / الشكل: `[4000, 17]`
- Numerical features / خصائص رقمية: `['input1', 'input2', 'input3', 'input4', 'input5', 'input6', 'input7', 'input8', 'input9', 'input10', 'input11', 'input12', 'input13', 'input14', 'input15', 'input16']`
- Categorical features / خصائص فئوية: `[]`
- Missing values / قيم مفقودة: `none`
- Duplicate rows / صفوف مكررة: `0`
- IQR outliers / قيم شاذة حسب IQR: `{'input1': 0, 'input2': 96, 'input3': 0, 'input4': 64, 'input5': 0, 'input6': 0, 'input7': 0, 'input8': 0, 'input9': 0, 'input10': 0, 'input11': 0, 'input12': 0, 'input13': 72, 'input14': 0, 'input15': 0, 'input16': 0}`
- Target / الهدف (categorical): `0: 430, 1: 423, 4: 421, 3: 410, 9: 406, 8: 392`

Figures are in `reports/figures/` with titles, labelled axes and explanations in the notebooks. الصور تحمل عناوين ومحاور واضحة وشروحاً داخل الدفتر الأول.

## 6. Preprocessing Steps / خطوات المعالجة
- Split before fitting any transformer (stratified for classification).
- Median imputation + scaling for numeric features; mode imputation + one-hot encoding for categorical ones.
- Deterministic feature engineering only; see notebook 02 and `src/preprocessing.py`.
- التقسيم أولاً، ثم تعلم التعويض والتحجيم والترميز من بيانات التدريب فقط.

## 7. Pipeline Architecture / بنية المسار
Pipeline: `preprocessor → transformer`. No labels in `fit`; explained variance / trustworthiness select and assess the embedding.

## 8. Model Training / تدريب النموذج
- `random_state=42`; cross-validation via `StratifiedKFold` (classification) or `KFold` (regression).
- Hyperparameters are tuned through the Pipeline; see `reports/training_summary.json`.

## 9. Evaluation Results / نتائج التقييم
| Metric | Value |
|---|---:|
| `Trustworthiness_10` | 0.9976 |
| `original_dimensions` | 16 |
| `embedding_dimensions` | 2 |
| `Neighbor_Label_Agreement` | 0.9809 |

**Best hyperparameters / أفضل معلمات:** `{"model__perplexity": 30}`

Metrics are computed on untouched data after tuning. المقاييس محسوبة بعد الضبط على بيانات لم يُستخدم لها التدريب.
The 2D plot is qualitative; trustworthiness and explained variance are the numerical checks. الرسم نوعي والمقاييس الرقمية هي الدليل.

## 10. Key Insights / رؤى رئيسية
- 16 stroke coordinates from handwritten digits; t-SNE's local-neighbourhood focus and perplexity trade-off are visible in the projection.
- Often reveals separated groups beautifully; robust to moderate noise.
- المعايير الجيدة لا تعني تلقائياً نموذجاً أفضل؛ راجع نوع الخطأ وتكلفته في المشكلة الحقيقية.

## 11. Limitations / القيود
- Slow, stochastic, global distances unreliable, no direct transform of new data by default.
- Dataset-specific limitations are documented in the source metadata.
- Comparing two plots without fixed random_state; treating cluster spacing as meaningful; tuning perplexity on labels.

## 12. How to Run the Project / طريقة التشغيل
```powershell
cd 04_Dimensionality_Reduction\d02_tsne
python src\data_loader.py
python src\preprocessing.py
python src\train.py
python src\evaluate.py
python src\visualization.py
jupyter notebook notebooks
```

## 13. References / مراجع
- [scikit-learn t-SNE](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html)
- [Original t-SNE paper](https://jmlr.org/papers/v9/vandermaaten08a.html)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [OpenML](https://www.openml.org/)

---

## Detailed Algorithm Education / شرح الخوارزمية بالتفصيل

1. **What is it? / ما هي؟**
   - EN: t-SNE converts pairwise distances into neighbour probabilities and minimizes KL divergence between original and embedded similarities.
   - AR: t-SNE يحوّل المسافات إلى احتمالات جوار ويقلل انحراف KL بين التشابه الأصلي والمُخفّض.
2. **What problem does it solve? / ما المشكلة التي تحلها؟**
   - EN: Visualize local structure of high-dimensional data in 2D/3D.
   - AR: تصوير البنية المحلية للبيانات عالية الأبعاد في بعدين أو ثلاثة.
3. **Intuition / كيف تعمل حدسياً**
   - EN: Points that are neighbours in high-dimensional space should stay neighbours on the plot; distant points are allowed to drift apart.
   - AR: النقاط المتجاورة أصلاً يجب أن تبقى متجاورة في الرسم، أما البعيدة فلا يهمها كثيراً.
4. **Mathematical foundation / الأساس الرياضي**
   - EN: p_ij ∝ exp(-‖x_i-x_j‖²/2σ_i²); q_ij ∝ 1/(1+‖z_i-z_j‖²); minimize KL(P‖Q).
   - AR: التشابه الأصلي غاوسي والمُخفّز ذيله أطول، ثم نقلل KL.
5. **Important equations / معادلات مهمة**
   - EN: Perplexity ≈ effective number of neighbours; gradient descent optimises embedding Z.
   - AR: الـ perplexity يمثل عدد الجيران الفعّال؛ التحسين يتم بالانحدار المتدرج.
6. **Important hyperparameters / معلمات مهمة**
   - EN: perplexity, learning_rate, init, max_iter, early_exaggeration.
   - AR: perplexity أهم معلمة؛ init='pca' يعطي بداية أكثر استقراراً.
7. **How each hyperparameter affects the model / أثر كل معلمة**
   - EN: Low perplexity focuses on tiny neighbourhoods; high perplexity approaches global structure; results are stochastic.
   - AR: القيمة الصغيرة تركز على جيران قليلين والكبيرة تقترب من البنية العامة؛ النتيجة عشوائية.
8. **When to use it / متى تستخدمها**
   - EN: Exploration and presentation of clusters in moderate-size data.
   - AR: الاستكشاف والعرض عندما تريد رؤية مجموعات في بيانات متوسطة.
9. **When to avoid it / متى تتجنبها**
   - EN: Feature extraction for downstream models, interpreting distances/axis units, very large n without approximations.
   - AR: استخراج خصائص لنموذج لاحق، أو تفسير المسافات على الرسم، أو البيانات الضخمة.
10. **Assumptions / الافتراضات**
   - EN: Local neighbourhoods carry the structure of interest; scaling is meaningful.
   - AR: 
11. **Advantages / المزايا**
   - EN: Often reveals separated groups beautifully; robust to moderate noise.
   - AR: 
12. **Disadvantages / العيوب**
   - EN: Slow, stochastic, global distances unreliable, no direct transform of new data by default.
   - AR: 
13. **Computational complexity / التعقيد الحسابي**
   - EN: O(n²) time/memory typical; Barnes-Hut helps for larger n.
   - AR: 
14. **Common mistakes / أخطاء شائعة**
   - EN: Comparing two plots without fixed random_state; treating cluster spacing as meaningful; tuning perplexity on labels.
   - AR: 
15. **Real-world applications / تطبيقات واقعية**
   - EN: Handwritten digit exploration (this project), single-cell visualization, image embeddings.
   - AR: 

### Simple example / مثال بسيط

```python
from sklearn.manifold import TSNE
tsne = TSNE(n_components=2, perplexity=30, init='pca', random_state=42)
Z = tsne.fit_transform(X_scaled)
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
pipeline = models.build_supervised_pipeline("d02_tsne", X_train) \
    if "dimensionality_reduction" in {"regression", "classification"} \
    else models.build_unsupervised_pipeline("d02_tsne", frame.drop(columns=["target"]))
print(type(pipeline.named_steps["model"]).__name__)
```

### Visual explanation / شرح بصري
The 2D plot is qualitative; trustworthiness and explained variance are the numerical checks. الرسم نوعي والمقاييس الرقمية هي الدليل. Open `notebooks/01_Data_Understanding_and_EDA.ipynb` and `notebooks/04_Model_Interpretation.ipynb` for the actual figures and their interpretation.
