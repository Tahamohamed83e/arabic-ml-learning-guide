# ML Algorithms Guide / دليل خوارزميات تعلّم الآلة

Start here before opening the individual projects. ابدأ من هنا قبل المشاريع العملية.

| File | What it gives you |
|---|---|
| `ML_Algorithms_Comparison.md` | Side-by-side table of all 18 algorithms: learning type, data needs, scaling, interpretability, strengths, weaknesses, use/avoid cases. |
| `Choosing_the_Right_Algorithm.md` | A decision path with trade-offs and exceptions — regression, classification, clustering, dimensionality reduction. |
| `Evaluation_Metrics_Guide.md` | Formulas, intuition and limitations for MAE/RMSE/R², precision/recall/F1/ROC-AUC/PR-AUC, silhouette/DB/CH and embedding metrics. |
| `Preprocessing_and_Feature_Engineering.md` | Leakage-safe order of operations, imputation, scaling, encoding, outlier handling and unsupervised specifics. |

## How to use this guide / كيفية الاستخدام

1. Read the comparison table once to build a mental map.
2. Use the decision guide when facing a new problem.
3. Before writing code, write down which metric matches the cost of errors.
4. Copy the Pipeline pattern from the preprocessing guide; never fit transformers on the full dataset.

## Arabic glossary (short) / مصطلحات عربية مختصرة

- Supervised learning = تعلّم مُشرف — data with labels.
- Unsupervised learning = تعلّم غير مُشرف — no labels.
- Leakage = تسريب البيانات — using test information while training.
- Imputation = تعويض القيم المفقودة.
- Encoding = ترميز الفئات.
- Scaling = تحجيم الخصائص.
- Cross-validation = التحقق المتبادل.
