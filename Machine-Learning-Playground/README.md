# Machine Learning Playground / ملعب تعلّمآلة التعلم

A hands-on, bilingual repository for learning machine learning through **complete, reproducible Data Science projects**. كل مشروع يطبق دورة عمل كاملة: فهم المشكلة، جمع البيانات، استكشافها، تنظيفها، هندسة الخصائص، بناء Pipeline، التدريب، التقييم، الضبط، والتفسير.

> **Language approach / نهج اللغة:** technical terms, algorithm names, function names and equations stay in English. Arabic is used to explain the intuition and the "why" behind each step.

---

## Status / الحالة

- 18 algorithm projects: 5 regression, 7 classification, 3 clustering, 3 dimensionality reduction.
- One distinct real-world dataset per project, downloaded from **OpenML / UCI mirrors / scikit-learn** because the Kaggle API is not installed or configured in this environment. No Kaggle download is claimed.
- `DATASET_REGISTRY.md` records each dataset's source URL, ID, shape, target, problem type, suitability and measured quality notes.
- All supervised projects use `ColumnTransformer` inside `sklearn.pipeline.Pipeline`, split before fitting preprocessing, and tune through the pipeline to avoid leakage.
- `umap-learn` is required only for `04_Dimensionality_Reduction/d03_umap`.

See `IMPLEMENTATION_PLAN.md` for the execution plan and `PROJECT_STATUS.md` (generated after verification) for the exact tested/untested status of each project.

---

## Arabic Documentation / التوثيق العربي 📚

دليل تعليمي عربي شامل مبني على **التنفيذ الفعلي** للمستودع: يشرح كل خوارزمية بعشرين نقطة، ويربطها بمجموعة بيانات حقيقية، ومسار `Pipeline` المستخدم، والمقاييس المحفوظة، والأشكال الموجودة فعلياً. المصطلحات التقنية تبقى بالإنجليزية.

- [الدليل العربي — الصفحة الرئيسية](06_Arabic_ML_Learning_Guide/README_AR.md)
- [00 — نظرة عامة على المشروع](06_Arabic_ML_Learning_Guide/00_Project_Overview_AR.ipynb)
- [01 — الانحدار: 5 خوارزميات](06_Arabic_ML_Learning_Guide/01_Regression_AR.ipynb)
- [02 — التصنيف: 7 خوارزميات](06_Arabic_ML_Learning_Guide/02_Classification_AR.ipynb)
- [03 — التجميع: 3 خوارزميات](06_Arabic_ML_Learning_Guide/03_Clustering_AR.ipynb)
- [04 — تقليل الأبعاد: 3 خوارزميات](06_Arabic_ML_Learning_Guide/04_Dimensionality_Reduction_AR.ipynb)
- [05 — كيف تختار خوارزمية؟ جدول 15 سمة + سيناريوهات A–E](06_Arabic_ML_Learning_Guide/05_How_To_Choose_An_Algorithm_AR.ipynb)

إعادة البناء والتحقق:

```powershell
python scripts/build_arabic_guide.py
python scripts/verify_arabic_guide.py
```

> كل رقم في هذا الدليل مأخوذ من `data/raw/dataset_info.json` أو `reports/metrics.json` أو `reports/training_summary.json`. لا توجد نتائج مُختلقة، والأشكال تُعرض فقط إن كانت ملفاتها موجودة. لا تُقارن المقاييس عبر مشاريع ذات بيانات مختلفة؛ راجع `05_Model_Comparison`.

---

## Repository map / خريطة المستودع

```
Machine-Learning-Playground/
├── 00_ML_Algorithms_Guide/        # comparison, decision, metrics, preprocessing guides
├── 01_Regression/                 # 5 projects
├── 02_Classification/             # 7 projects
├── 03_Clustering/                 # 3 projects
├── 04_Dimensionality_Reduction/   # 3 projects
├── 05_Model_Comparison/           # 3 comparison notebooks
├── 06_Arabic_ML_Learning_Guide/   # 6 Arabic teaching notebooks + README_AR.md
├── ml_playground/                 # shared, tested helper package
├── scripts/                       # build, download, train-all utilities
└── requirements.txt
```

Each algorithm project follows:

```
Algorithm_Name/
├── README.md                       # bilingual education + project report
├── data/raw/                       # downloaded real dataset + source info
├── data/processed/                 # train/test splits
├── notebooks/01_Data_Understanding_and_EDA.ipynb
├── notebooks/02_Data_Preprocessing_and_Feature_Engineering.ipynb
├── notebooks/03_Model_Training_and_Evaluation.ipynb
├── notebooks/04_Model_Interpretation.ipynb
├── src/{data_loader,preprocessing,train,evaluate,visualization}.py
├── models/                         # trained pipeline + metrics JSON
├── reports/figures/                # generated visualisations
└── requirements.txt
```

---

## Setup / التثبيت

```powershell
python -m pip install -r requirements.txt
```

Optional Kaggle replacement workflow (only if you configure your own token outside this repository):

```powershell
python -m pip install kaggle
# Place kaggle.json in %USERPROFILE%\.kaggle\kaggle.json (never commit it)
```

## Run one project / تشغيل مشروع واحد

```powershell
cd 01_Regression\r01_linear_regression
python src\data_loader.py            # checks/loads the raw dataset
python src\preprocessing.py          # writes data/processed/train.csv and test.csv
python src\train.py                  # tunes + trains + saves models/ + reports/metrics.json
python src\evaluate.py               # reloads the model and prints evaluation metrics
python src\visualization.py          # refreshes EDA and diagnostic figures
jupyter notebook notebooks           # explore the four notebooks in order
```

Download all datasets and train all projects from the repository root:

```powershell
python scripts\download_datasets.py   # also refreshes DATASET_REGISTRY.md
python scripts\build_projects.py
python scripts\build_comparisons.py
python scripts\train_all.py
python scripts\run_notebooks.py --all
python scripts\generate_all_figures.py
python scripts\verify_repository.py
```

---

## Suggested learning order / ترتيب التعلّم

1. `00_ML_Algorithms_Guide/` — read comparison, choosing, metrics, preprocessing.
2. Linear → Polynomial → Ridge → Lasso → ElasticNet (regression fundamentals and regularization).
3. Logistic → KNN → SVM → Decision Tree → Random Forest → Naive Bayes → Gradient Boosting.
4. KMeans → DBSCAN → Hierarchical (unsupervised structure discovery).
5. PCA → t-SNE → UMAP (compressed representations and visualisation).
6. `05_Model_Comparison/` — compare fairly and choose pragmatically.

---

## References / مراجع

- Scikit-learn documentation: <https://scikit-learn.org/stable/>
- OpenML: <https://www.openml.org/>
- UCI Machine Learning Repository: <https://archive.ics.uci.edu/>
- Python Data Science Handbook: <https://jakevdp.github.io/PythonDataScienceHandbook/>
- ESL (Hastie, Tibshirani, Friedman): <https://hastie.su.domains/ElemStatLearn/>
