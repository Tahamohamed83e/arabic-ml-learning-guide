# UMAP — d03_umap

Bilingual educational project / مشروع تعليمي ثنائي اللغة. Algorithm names, Python functions and equations stay in English; Arabic explains the reasoning.

## 1. Project Overview / نظرة عامة
UMAP builds a fuzzy graph of neighbourhoods and optimizes a low-dimensional graph with similar topology.

UMAP يبني رسماً ضبابياً للجوار ثم يحسّن رسماً منخفض الأبعاد بطوبولوجيا مشابهة. المشروع يطبق دورة عمل كاملة من فهم المشكلة إلى تفسير النموذج.

## 2. Learning Objectives / أهداف التعلّم
- Understand when and why `UMAP` is appropriate.
- Perform EDA, cleaning, preprocessing and feature engineering without leakage.
- Build and tune a scikit-learn Pipeline and interpret the result.
- فهم متى تستخدم الخوارزمية، وكيف تحمي البيانات من التسريب، وكيف تقرأ النتائج بشكل ناقد.

## 3. Dataset Source / مصدر البيانات
- Dataset / البيانات: **OpenML: mfeat-factors (v1)**
- Downloaded from / مُنزّلة من: [https://www.openml.org/d/12](https://www.openml.org/d/12)
- Original source / المصدر الأصلي: [http://archive.ics.uci.edu/ml/datasets/Multiple+Features](http://archive.ics.uci.edu/ml/datasets/Multiple+Features)
- Rows × columns / الصفوف × الأعمدة: 2000 × 217
- Target / الهدف: Handwritten digit class (0-9), used for visual assessment only.
- Acquisition / طريقة الجلب: `openml` via an openly accessible API (no Kaggle credentials used).

**Why this dataset / لماذا هذه البيانات؟** 216 factor features per digit; UMAP's balance of local and global structure can be compared with trustworthiness and a 2D plot.

## 4. Problem Definition / تعريف المشكلة
Fast nonlinear dimensionality reduction balancing local detail and global layout.

تقليل أبعاد غير خطي سريع يوازن التفاصيل المحلية والبنية العامة. الهدف في ملف البيانات يسمى `target` دائماً؛ في المشاريع غير المشرفة يُستخدم للتقييم الخارجي فقط.

## 5. EDA Summary / ملخص التحليل الاستكشافي
- Shape / الشكل: `[2000, 217]`
- Numerical features / خصائص رقمية: `['att1', 'att2', 'att3', 'att4', 'att5', 'att6', 'att7', 'att8', 'att9', 'att10', 'att11', 'att12', 'att13', 'att14', 'att15', 'att16', 'att17', 'att18', 'att19', 'att20', 'att21', 'att22', 'att23', 'att24', 'att25', 'att26', 'att27', 'att28', 'att29', 'att30', 'att31', 'att32', 'att33', 'att34', 'att35', 'att36', 'att37', 'att38', 'att39', 'att40', 'att41', 'att42', 'att43', 'att44', 'att45', 'att46', 'att47', 'att48', 'att49', 'att50', 'att51', 'att52', 'att53', 'att54', 'att55', 'att56', 'att57', 'att58', 'att59', 'att60', 'att61', 'att62', 'att63', 'att64', 'att65', 'att66', 'att67', 'att68', 'att69', 'att70', 'att71', 'att72', 'att73', 'att74', 'att75', 'att76', 'att77', 'att78', 'att79', 'att80', 'att81', 'att82', 'att83', 'att84', 'att85', 'att86', 'att87', 'att88', 'att89', 'att90', 'att91', 'att92', 'att93', 'att94', 'att95', 'att96', 'att97', 'att98', 'att99', 'att100', 'att101', 'att102', 'att103', 'att104', 'att105', 'att106', 'att107', 'att108', 'att109', 'att110', 'att111', 'att112', 'att113', 'att114', 'att115', 'att116', 'att117', 'att118', 'att119', 'att120', 'att121', 'att122', 'att123', 'att124', 'att125', 'att126', 'att127', 'att128', 'att129', 'att130', 'att131', 'att132', 'att133', 'att134', 'att135', 'att136', 'att137', 'att138', 'att139', 'att140', 'att141', 'att142', 'att143', 'att144', 'att145', 'att146', 'att147', 'att148', 'att149', 'att150', 'att151', 'att152', 'att153', 'att154', 'att155', 'att156', 'att157', 'att158', 'att159', 'att160', 'att161', 'att162', 'att163', 'att164', 'att165', 'att166', 'att167', 'att168', 'att169', 'att170', 'att171', 'att172', 'att173', 'att174', 'att175', 'att176', 'att177', 'att178', 'att179', 'att180', 'att181', 'att182', 'att183', 'att184', 'att185', 'att186', 'att187', 'att188', 'att189', 'att190', 'att191', 'att192', 'att193', 'att194', 'att195', 'att196', 'att197', 'att198', 'att199', 'att200', 'att201', 'att202', 'att203', 'att204', 'att205', 'att206', 'att207', 'att208', 'att209', 'att210', 'att211', 'att212', 'att213', 'att214', 'att215', 'att216']`
- Categorical features / خصائص فئوية: `[]`
- Missing values / قيم مفقودة: `none`
- Duplicate rows / صفوف مكررة: `6`
- IQR outliers / قيم شاذة حسب IQR: `{'att1': 0, 'att2': 0, 'att3': 2, 'att4': 4, 'att5': 59, 'att6': 224, 'att7': 0, 'att8': 0, 'att9': 0, 'att10': 0, 'att11': 0, 'att12': 0, 'att13': 0, 'att14': 18, 'att15': 25, 'att16': 21, 'att17': 27, 'att18': 12, 'att19': 0, 'att20': 4, 'att21': 0, 'att22': 8, 'att23': 0, 'att24': 12, 'att25': 19, 'att26': 0, 'att27': 21, 'att28': 20, 'att29': 9, 'att30': 66, 'att31': 0, 'att32': 5, 'att33': 0, 'att34': 0, 'att35': 0, 'att36': 0, 'att37': 13, 'att38': 3, 'att39': 12, 'att40': 7, 'att41': 24, 'att42': 7, 'att43': 0, 'att44': 0, 'att45': 0, 'att46': 1, 'att47': 0, 'att48': 0, 'att49': 7, 'att50': 5, 'att51': 13, 'att52': 14, 'att53': 2, 'att54': 58, 'att55': 0, 'att56': 0, 'att57': 0, 'att58': 7, 'att59': 0, 'att60': 91, 'att61': 12, 'att62': 6, 'att63': 11, 'att64': 10, 'att65': 24, 'att66': 29, 'att67': 0, 'att68': 0, 'att69': 0, 'att70': 0, 'att71': 19, 'att72': 0, 'att73': 4, 'att74': 5, 'att75': 25, 'att76': 6, 'att77': 48, 'att78': 0, 'att79': 0, 'att80': 0, 'att81': 0, 'att82': 3, 'att83': 22, 'att84': 0, 'att85': 11, 'att86': 75, 'att87': 34, 'att88': 5, 'att89': 20, 'att90': 13, 'att91': 0, 'att92': 10, 'att93': 0, 'att94': 0, 'att95': 3, 'att96': 104, 'att97': 68, 'att98': 19, 'att99': 10, 'att100': 1, 'att101': 26, 'att102': 18, 'att103': 0, 'att104': 0, 'att105': 0, 'att106': 1, 'att107': 0, 'att108': 0, 'att109': 0, 'att110': 10, 'att111': 1, 'att112': 36, 'att113': 65, 'att114': 129, 'att115': 0, 'att116': 8, 'att117': 0, 'att118': 0, 'att119': 0, 'att120': 2, 'att121': 12, 'att122': 11, 'att123': 2, 'att124': 14, 'att125': 40, 'att126': 17, 'att127': 0, 'att128': 5, 'att129': 0, 'att130': 0, 'att131': 4, 'att132': 0, 'att133': 48, 'att134': 1, 'att135': 1, 'att136': 13, 'att137': 9, 'att138': 2, 'att139': 0, 'att140': 0, 'att141': 0, 'att142': 0, 'att143': 3, 'att144': 0, 'att145': 3, 'att146': 1, 'att147': 1, 'att148': 1, 'att149': 3, 'att150': 11, 'att151': 0, 'att152': 0, 'att153': 0, 'att154': 0, 'att155': 0, 'att156': 103, 'att157': 0, 'att158': 43, 'att159': 20, 'att160': 8, 'att161': 48, 'att162': 24, 'att163': 19, 'att164': 0, 'att165': 0, 'att166': 1, 'att167': 0, 'att168': 4, 'att169': 48, 'att170': 34, 'att171': 16, 'att172': 10, 'att173': 99, 'att174': 26, 'att175': 4, 'att176': 9, 'att177': 0, 'att178': 3, 'att179': 0, 'att180': 0, 'att181': 0, 'att182': 34, 'att183': 2, 'att184': 39, 'att185': 60, 'att186': 209, 'att187': 0, 'att188': 0, 'att189': 0, 'att190': 0, 'att191': 0, 'att192': 0, 'att193': 1, 'att194': 18, 'att195': 6, 'att196': 3, 'att197': 59, 'att198': 0, 'att199': 0, 'att200': 0, 'att201': 0, 'att202': 7, 'att203': 1, 'att204': 0, 'att205': 3, 'att206': 15, 'att207': 1, 'att208': 4, 'att209': 58, 'att210': 45, 'att211': 1, 'att212': 0, 'att213': 28, 'att214': 0, 'att215': 6, 'att216': 54}`
- Target / الهدف (categorical): `1: 200, 2: 200, 3: 200, 4: 200, 5: 200, 6: 200`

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
| `Trustworthiness_10` | 0.9895 |
| `original_dimensions` | 216 |
| `embedding_dimensions` | 2 |
| `Neighbor_Label_Agreement` | 0.9411 |

**Best hyperparameters / أفضل معلمات:** `{"model__n_neighbors": 15, "model__min_dist": 0.1}`

Metrics are computed on untouched data after tuning. المقاييس محسوبة بعد الضبط على بيانات لم يُستخدم لها التدريب.
The 2D plot is qualitative; trustworthiness and explained variance are the numerical checks. الرسم نوعي والمقاييس الرقمية هي الدليل.

## 10. Key Insights / رؤى رئيسية
- 216 factor features per digit; UMAP's balance of local and global structure can be compared with trustworthiness and a 2D plot.
- Faster than t-SNE, transform() available for new data, tunable local/global balance.
- المعايير الجيدة لا تعني تلقائياً نموذجاً أفضل؛ راجع نوع الخطأ وتكلفته في المشكلة الحقيقية.

## 11. Limitations / القيود
- Requires umap-learn, hyperparameter-sensitive, visual output can be misleading.
- Dataset-specific limitations are documented in the source metadata.
- Installing nothing and expecting import to work; comparing plots with different seeds; reading axes as units.

## 12. How to Run the Project / طريقة التشغيل
```powershell
cd 04_Dimensionality_Reduction\d03_umap
python src\data_loader.py
python src\preprocessing.py
python src\train.py
python src\evaluate.py
python src\visualization.py
jupyter notebook notebooks
```

## 13. References / مراجع
- [UMAP documentation](https://umap-learn.readthedocs.io/)
- [UMAP paper](https://arxiv.org/abs/1802.03426)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [OpenML](https://www.openml.org/)

---

## Detailed Algorithm Education / شرح الخوارزمية بالتفصيل

1. **What is it? / ما هي؟**
   - EN: UMAP builds a fuzzy graph of neighbourhoods and optimizes a low-dimensional graph with similar topology.
   - AR: UMAP يبني رسماً ضبابياً للجوار ثم يحسّن رسماً منخفض الأبعاد بطوبولوجيا مشابهة.
2. **What problem does it solve? / ما المشكلة التي تحلها؟**
   - EN: Fast nonlinear dimensionality reduction balancing local detail and global layout.
   - AR: تقليل أبعاد غير خطي سريع يوازن التفاصيل المحلية والبنية العامة.
3. **Intuition / كيف تعمل حدسياً**
   - EN: Each point gets a fuzzy neighbourhood radius; UMAP arranges points so those fuzzy neighbourhoods overlap similarly in 2D.
   - AR: لكل نقطة جوار ضبابي؛ يرتب الرسوم بحيث تتداخل هذه الجيرات بنفس الطريقة في بعدين.
4. **Mathematical foundation / الأساس الرياضي**
   - EN: Fuzzy simplicial sets represent weighted neighbour relations; cross-entropy between original and embedded graphs is minimized.
   - AR: علاقات الجوار تُوزن ثم تُقلّل الإنتروبيا المتقاطعة بين الرسمين.
5. **Important equations / معادلات مهمة**
   - EN: n_neighbors sets local window size; min_dist controls how tightly points can pack.
   - AR: n_neighbors يحدد حجم النافذة المحلية و min_dist يحدد التباعد الأدنى.
6. **Important hyperparameters / معلمات مهمة**
   - EN: n_neighbors, min_dist, n_components, metric, random_state.
   - AR: n_neighbors و min_dist يغيران شكل الرسم كثيراً.
7. **How each hyperparameter affects the model / أثر كل معلمة**
   - EN: Small n_neighbors → fine local detail; large → more global view; min_dist≈0 gives tight islands.
   - AR: الصغير يعطي تفاصيل محلية والكبير صورة أشمل؛ min_dist الصغير يجمع النقاط.
8. **When to use it / متى تستخدمها**
   - EN: Visualizing moderate/large high-dimensional data with better global structure than t-SNE.
   - AR: تصور بيانات متوسطة إلى كبيرة مع بنية عامة أفضل نسبياً من t-SNE.
9. **When to avoid it / متى تتجنبها**
   - EN: Claiming exact metric preservation; low-dimensional embedding as model input without validation.
   - AR: ادعاء الحفاظ على المسافات بدقة أو استخدام الرسم كخصائص دون تحقق.
10. **Assumptions / الافتراضات**
   - EN: Data lies on a manifold sampled sufficiently; distances are meaningful after scaling.
   - AR: 
11. **Advantages / المزايا**
   - EN: Faster than t-SNE, transform() available for new data, tunable local/global balance.
   - AR: 
12. **Disadvantages / العيوب**
   - EN: Requires umap-learn, hyperparameter-sensitive, visual output can be misleading.
   - AR: 
13. **Computational complexity / التعقيد الحسابي**
   - EN: Approximately O(n^1.14) in practice with approximate nearest neighbours.
   - AR: 
14. **Common mistakes / أخطاء شائعة**
   - EN: Installing nothing and expecting import to work; comparing plots with different seeds; reading axes as units.
   - AR: 
15. **Real-world applications / تطبيقات واقعية**
   - EN: Handwritten factor features (this project), single-cell data, document embeddings.
   - AR: 

### Simple example / مثال بسيط

```python
import umap
reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
Z = reducer.fit_transform(X_scaled)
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
pipeline = models.build_supervised_pipeline("d03_umap", X_train) \
    if "dimensionality_reduction" in {"regression", "classification"} \
    else models.build_unsupervised_pipeline("d03_umap", frame.drop(columns=["target"]))
print(type(pipeline.named_steps["model"]).__name__)
```

### Visual explanation / شرح بصري
The 2D plot is qualitative; trustworthiness and explained variance are the numerical checks. الرسم نوعي والمقاييس الرقمية هي الدليل. Open `notebooks/01_Data_Understanding_and_EDA.ipynb` and `notebooks/04_Model_Interpretation.ipynb` for the actual figures and their interpretation.
