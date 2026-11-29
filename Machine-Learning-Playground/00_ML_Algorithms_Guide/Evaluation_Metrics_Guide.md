# Evaluation Metrics Guide / دليل مقاييس التقييم

A metric is a compressed answer to a specific question. Choosing the wrong one can produce a "good" model that fails in practice. المقياس يجب أن يعكس تكلفة الخطأ في المشكلة الحقيقية.

## Regression / الانحدار

Let $y_i$ be true values, $\hat y_i$ predictions, $n$ samples, $p$ predictors.

| Metric | Formula | What it answers | Limitation |
|---|---|---|---|
| MAE | $\frac{1}{n}\sum \\|y_i-\hat y_i\\|$ | Average absolute error in target units | Treats all errors linearly; not differentiable at 0 |
| MSE | $\frac{1}{n}\sum (y_i-\hat y_i)^2$ | Squared error; penalizes large misses | Units are squared; outlier-sensitive |
| RMSE | $\sqrt{\text{MSE}}$ | Error in original units, large misses weighted | Still outlier-sensitive |
| R² | $1-\frac{SS_{res}}{SS_{tot}}$ | Fraction of variance explained | Can be negative; grows when adding features |
| Adjusted R² | $1-(1-R^2)\frac{n-1}{n-p-1}$ | R² penalized by feature count | Still not a causal measure |

Use MAE when every unit of error costs the same; RMSE when large errors are much worse. Use Adjusted R² when comparing models with different numbers of predictors.

## Classification / التصنيف

Define TP, TN, FP, FN from the confusion matrix.

| Metric | Formula | Use when | Limitation |
|---|---|---|---|
| Accuracy | $(TP+TN)/n$ | Classes are balanced and error costs similar | Misleading with imbalance |
| Precision | $TP/(TP+FP)$ | False positives are costly (spam filtering) | Ignores missed positives |
| Recall | $TP/(TP+FN)$ | False negatives are costly (disease screening) | Can be gamed by predicting positive often |
| F1 | $2\frac{P\cdot R}{P+R}$ | Need one balanced number | Ignores TN; equal weight to P/R may not match reality |
| Confusion matrix | table of TP/TN/FP/FN | Need to see *which* errors occur | Not a single score |
| ROC-AUC | Area under TPR vs FPR | Ranking quality across thresholds | Optimistic with heavy imbalance |
| PR-AUC | Area under Precision vs Recall | Rare positive class matters | Baseline depends on prevalence |

**Never report accuracy alone / لا تستخدم accuracy وحدها.** In this repository every classification report includes precision, recall, F1, confusion matrix and, where probabilities exist, ROC-AUC/PR-AUC. For multiclass we use weighted averages plus ROC-AUC (OvR) and macro PR-AUC; for binary problems we additionally report positive-class precision/recall/F1.

**Threshold note / ملاحظة العتبة:** probabilities become class labels only after choosing a threshold (default 0.5). In imbalanced problems, tuning this threshold on validation data can be more valuable than changing the algorithm.

## Clustering / التجميع

| Metric | Range | Interpretation | Limitation |
|---|---|---|---|
| Silhouette | [-1, 1], higher better | Separation vs cohesion | Biased toward convex clusters; ignores cluster shape diversity |
| Davies-Bouldin | ≥ 0, lower better | Average worst-case cluster similarity | Sensitive to metric choice |
| Calinski-Harabasz | higher better | Between/within dispersion ratio | Favours certain cluster counts; brittle with noise |

Because clustering has no labels, these are *internal* scores. When labels exist (wine cultivars, wheat seeds, banknotes) we also compute them as **external evidence after fitting**, but never feed labels into the model.

## Dimensionality Reduction / تقليل الأبعاد

- **Explained variance ratio (PCA):** fraction of total variance captured per component. Cumulative sum answers "how much information is kept?" Limitation: variance is not always the same as useful class information.
- **Trustworthiness (t-SNE/UMAP/PCA):** checks whether points that are neighbours in the original space remain neighbours in the embedding. Higher is better.
- **Neighbour-label agreement:** fraction of nearest embedded neighbours sharing the same known label. Useful for visual assessment, not a substitute for a downstream classifier.
- **Visual inspection:** tight, separated colour groups are encouraging; axes in t-SNE/UMAP have no unit meaning.

## Reproducibility / قابلية التكرار

- Use the same split and CV folds for all compared models.
- Report the random_state and the scorer used for tuning.
- Store raw metrics as JSON (`reports/metrics.json`) so figures can be audited.
