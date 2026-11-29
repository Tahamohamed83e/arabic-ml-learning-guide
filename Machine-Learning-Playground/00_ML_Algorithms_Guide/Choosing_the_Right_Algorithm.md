# Choosing the Right Algorithm / اختيار الخوارزمية المناسبة

A practical decision guide with trade-offs and exceptions. لا توجد قاعدة مطلقة؛ استخدم هذا كخريطة ثم تحقق تجريبياً.

## 1. Start with the target / ابدأ بالمتغير الهدف

| Question | Likely family | Arabic explanation |
|---|---|---|
| Is the target continuous (price, score, temperature)? | Regression | إذا كان الهدف رقماً مستمراً فابدأ بانحدار خطي كخط أساس، ثم جرّب النماذج غير الخطية. |
| Is the target a class (spam / not spam, species)? | Classification | إذا كان الهدف فئة، استخدم مصنّفاً ولا تستخدم مقاييس انحدار. |
| Are there no labels and we need groups? | Clustering | بدون تسميات نبحث عن بنية داخلية؛ التسميات إن وُجدت تُستخدم للتقييم فقط. |
| Are there many features and we need compression or a 2D view? | Dimensionality Reduction | تقليل الأبعاد يقلل الضجيج ويسمح بالتصور، لكنه ليس دائماً خطوة قبل التصنيف. |

**Exception / استثناء:** you may turn a continuous score into classes (e.g. wine quality ≥ 7) if the business question is about a threshold. Do this only when the threshold is meaningful, never to make a metric look better.

## 2. Regression decision path / مسار الانحدار

1. Plot features vs target and check linearity. ارسم العلاقات أولاً.
2. Baseline: `LinearRegression`.
3. Curvature visible? Try `PolynomialRegression` with degree 2, then 3, and watch validation error. If it explodes, reduce degree.
4. Many correlated features? Try `Ridge`. If you want automatic feature selection, `Lasso`. If correlations are grouped, `ElasticNet`.
5. Strong nonlinear interactions and enough data? A tree ensemble may win, but you lose simple coefficient interpretation.

**Trade-off / مفاضلة:** Lasso gives a sparse story but can pick an arbitrary feature from a correlated group; Ridge keeps all and is usually more stable for prediction.

## 3. Classification decision path / مسار التصنيف

1. Baseline: `LogisticRegression` with scaling. It gives probabilities and coefficients.
2. Very small dataset and meaningful distance? `KNN` (tune K, use stratification).
3. Clear margin in medium dimensions? `SVM` (linear kernel first, RBF second).
4. Need readable rules? `DecisionTree` (prune via max_depth/min_samples_leaf).
5. Need robust accuracy with tabular data? `RandomForest`, then `GradientBoosting` if you can afford tuning.
6. Mostly binary/categorical features and a fast baseline? `NaiveBayes`.

**Class imbalance / عدم توازن الفئات:** prefer recall, F1, PR-AUC and a confusion matrix. Accuracy can be high while the rare class is completely missed. Use stratified splits and stratified CV.

**Probability quality / جودة الاحتمالات:** logistic regression is often better calibrated than an uncalibrated boosted tree. If decisions depend on thresholds, check calibration curves.

## 4. Unsupervised decision path / مسار التعلم غير المشرف

1. Do you expect roughly round, equal-sized groups? `K-Means` (choose K with silhouette/elbow).
2. Do you expect irregular shapes or noise points? `DBSCAN` (tune eps/min_samples; inspect the noise fraction).
3. Is n small and do you want a hierarchy? `AgglomerativeClustering` + dendrogram.
4. Do you need compression with linear components? `PCA` (read explained variance).
5. Do you need a 2D picture of nonlinear neighbours? `t-SNE` or `UMAP`; never treat axis distances as meaningful units.

**Important / مهم:** scaling changes clustering and embeddings dramatically. Fit the scaler on training data only; for unsupervised projects, "training data" is the data passed to `fit`.

## 5. Trade-offs that matter in practice / مفاضلات عملية

- **Interpretability vs accuracy:** a slightly worse logistic model may be preferred in medicine or credit because reasons can be explained.
- **Latency vs training cost:** KNN trains instantly but predicts slowly; boosting trains slowly but predicts fast.
- **Stability vs flexibility:** deeper trees fit training data better but change a lot with small data perturbations.
- **Metric vs reality:** optimize the metric that matches the cost of errors (recall for missed disease, precision for false spam blocking).
- **Leakage risk / خطر التسريب:** any scaler, imputer, encoder or selector must be inside the Pipeline and fitted only on training folds.

## 6. A simple checklist / قائمة تحقق

- [ ] Did I split before fitting any preprocessing?
- [ ] Is the split stratified for classification?
- [ ] Are metrics appropriate for the problem type and class balance?
- [ ] Did I compare with a simple baseline?
- [ ] Did I inspect errors, not only aggregate scores?
- [ ] Can I explain the model to a non-technical stakeholder?
