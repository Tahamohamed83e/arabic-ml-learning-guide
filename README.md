# Machine Learning Playground — مستودع تعلّم آلة التعلم

هذا مستودع **جديد** يحتوي على مجلد مشروع كامل لتعلّم آلة التعلم بالتطبيق العملي: `Machine-Learning-Playground/`.

المشروع تعليمي بالكامل بالعربية والإنجليزية، ومبني على **18 مشروعاً حقيقياً** ببيانات من OpenML وUCI mirrors ومجموعات scikit-learn المدمجة. لا يُدعى تنزيل من Kaggle؛ مصدر كل بيانات موثّق في `Machine-Learning-Playground/DATASET_REGISTRY.md`.

## محتويات المجلد `Machine-Learning-Playground/`

| المسار | الوصف |
|---|---|
| [`README.md`](Machine-Learning-Playground/README.md) | المدخل الرئيسي: الحالة، التثبيت، التشغيل، وترتيب التعلّم. |
| [`00_ML_Algorithms_Guide/`](Machine-Learning-Playground/00_ML_Algorithms_Guide/README.md) | 5 ملفات إرشادية للمقارنة واختيار الخوارزمية والمقاييس والمعالجة. |
| [`01_Regression/`](Machine-Learning-Playground/01_Regression/) | 5 مشاريع انحدار: Linear، Polynomial، Ridge، Lasso، ElasticNet. |
| [`02_Classification/`](Machine-Learning-Playground/02_Classification/) | 7 مشاريع تصنيف: Logistic، KNN، SVM، Decision Tree، Random Forest، Naive Bayes، Gradient Boosting. |
| [`03_Clustering/`](Machine-Learning-Playground/03_Clustering/) | 3 مشاريع تجميع: K-Means، DBSCAN، Hierarchical. |
| [`04_Dimensionality_Reduction/`](Machine-Learning-Playground/04_Dimensionality_Reduction/) | 3 مشاريع تقليل أبعاد: PCA، t-SNE، UMAP. |
| [`05_Model_Comparison/`](Machine-Learning-Playground/05_Model_Comparison/README.md) | 3 دفاتر مقارنة عادلة على بيانات واحدة ونفس التقسيم. |
| [`06_Arabic_ML_Learning_Guide/`](Machine-Learning-Playground/06_Arabic_ML_Learning_Guide/README_AR.md) | **دليل عربي شامل**: 6 دفاتر، 20 نقطة تعليمية لكل خوارزمية، جدول 15 سمة، وسيناريوهات A–E. |
| [`ml_playground/`](Machine-Learning-Playground/ml_playground/) | 10 وحدات مشتركة: registry، preprocessing، models، training، evaluation، EDA، visualization، notebook factory. |
| [`scripts/`](Machine-Learning-Playground/scripts/) | 17 سكربت للبناء والتدريب والتنزيل والتحقق وتوليد الدليل العربي. |
| [`DATASET_REGISTRY.md`](Machine-Learning-Playground/DATASET_REGISTRY.md) | سجل مصادر البيانات وأحجامها وأهدافها. |
| [`PROJECT_STATUS.md`](Machine-Learning-Playground/PROJECT_STATUS.md) | حالة التحقق لكل مشروع. |
| [`FINAL_DELIVERABLES.md`](Machine-Learning-Playground/FINAL_DELIVERABLES.md) | حصيلة الملفات والنتائج الموثقة. |

كل مشروع داخل الفئات الأربع يحتوي على:

- `README.md`: شرح تعليمي + تقرير نتائج فعلية.
- `data/raw/dataset.csv` و`dataset_info.json`: البيانات ومصدرها.
- `data/processed/`: التقسيم بعد المعالجة.
- `notebooks/01` إلى `04`: فهم البيانات، المعالجة، التدريب، التفسير.
- `src/`: خمسة ملفات `data_loader` و`preprocessing` و`train` و`evaluate` و`visualization`.
- `models/` و`reports/`: النموذج والمقاييس والأشكال.

## الحالة الموثقة

- 18/18 مشروع مُدرَّب ومُقيَّم (`training_status.json`).
- 75/75 دفتر مشروع ومقارنة تم تنفيذها (`notebook_execution_status.json`).
- 6/6 دفاتر الدليل العربي تم التحقق منها وتنفيذها (`scripts/verify_arabic_guide.py`).
- 18/18 مشروع أنتج أشكاله (`figure_status.json`).
- `scripts/verify_repository.py`: **0 problems**.

## التشغيل

```powershell
cd M:\ML\Machine-Learning-Playground
python -m pip install -r requirements.txt
python scripts\verify_repository.py
python scripts\verify_arabic_guide.py
```

لإعادة البناء من الصفر راجع قسم «Exact commands» في `FINAL_DELIVERABLES.md`.

## ملاحظة Git

هذا ريبو محلي جديد. لا يوجد remote مُعدّ بعد؛ بعد إضافة ريبو بعيد:

```powershell
git remote add origin <رابط-الريبو>
git push -u origin HEAD
```

الملفات الكبيرة المولّدة (مثل `*.csv` و`*.joblib`) مستبعدة بقواعد `.gitignore` الموجودة داخل المشروع ويمكن إعادة توليدها بالسكربتات.
