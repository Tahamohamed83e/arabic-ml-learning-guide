# Model Comparison / مقارنة النماذج

Three notebooks compare algorithm families under fair conditions. Each notebook uses **one shared dataset, one split, one preprocessing definition and the same CV folds**; only the estimator changes.

| Notebook | Shared dataset | Models compared | Main metrics |
|---|---|---|---|
| `Regression_Comparison.ipynb` | California housing (from `r02`) | Linear, Ridge, Lasso, ElasticNet, Polynomial | CV RMSE, Test RMSE/MAE/R²/Adjusted R² |
| `Classification_Comparison.ipynb` | German credit (from `c07`) | Logistic, KNN, SVM, Tree, Random Forest, Naive Bayes, Gradient Boosting | F1 weighted, precision/recall, ROC-AUC/PR-AUC, confusion matrices |
| `Clustering_Comparison.ipynb` | Wine (from `k01`) | K-Means, DBSCAN, Hierarchical | Silhouette, Davies-Bouldin, Calinski-Harabasz, ARI (external only) |

## Fairness rules / قواعد المقارنة العادلة

1. Same `random_state=42` and identical train/test partition.
2. Preprocessing fitted after the split and refitted inside every CV fold.
3. Same CV strategy: `KFold` for regression, `StratifiedKFold` for classification.
4. Test data touched once, after model selection.
5. Clustering labels never enter `fit`; they are external validation only.

## Run / التشغيل

```powershell
cd 05_Model_Comparison
jupyter notebook
# or execute a single notebook:
jupyter nbconvert --to notebook --execute Classification_Comparison.ipynb --output Classification_Comparison.executed.ipynb
```

Figures produced by the notebooks are saved in `*_figures/` and `regression_diagnostics/` inside this folder.

## Interpretation reminder / تذكير

The highest score is not automatically the best choice. Consider interpretability, calibration, latency, error cost and stability across folds. الأرقام أداة مساعدة للقرار، وليست قراراً بحد ذاتها.
