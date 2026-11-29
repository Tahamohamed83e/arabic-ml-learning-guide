# الدليل العربي لتعلّم آلة التعلم / Arabic ML Learning Guide

هذا الدليل شروح تعليمية عربية مستندة إلى **التنفيذ الفعلي** للمستودع، لا إلى أمثلة وهمية. كل خوارزمية تُشرح بعشرين نقطة، وتُنسب إلى مشروع حقيقي ببياناته ومقاييسه المحفوظة وأشكاله الموجودة.

## الدفاتر / Notebooks

- [00_Project_Overview_AR.ipynb](00_Project_Overview_AR.ipynb) — نظرة عامة على المستودع ومنهجيته
- [01_Regression_AR.ipynb](01_Regression_AR.ipynb) — الانحدار: 5 خوارزميات
- [02_Classification_AR.ipynb](02_Classification_AR.ipynb) — التصنيف: 7 خوارزميات
- [03_Clustering_AR.ipynb](03_Clustering_AR.ipynb) — التجميع: 3 خوارزميات
- [04_Dimensionality_Reduction_AR.ipynb](04_Dimensionality_Reduction_AR.ipynb) — تقليل الأبعاد: 3 خوارزميات
- [05_How_To_Choose_An_Algorithm_AR.ipynb](05_How_To_Choose_An_Algorithm_AR.ipynb) — كيف تختار الخوارزمية؟ جدول 15 سمة + سيناريوهات A–E

## ما الذي تجده في كل دفتر؟

- تعريف الخوارزمية وتشبيه عربي، ثم خطواتها والأساس الرياضي مع صيغ LaTeX.
- شرح الرموز، الافتراضات، المزايا، القيود، وأهم المعلمات (Hyperparameters).
- حقوق البيانات من `data/raw/dataset_info.json`: المصدر، الحجم، الخصائص، والهدف.
- المسار الفعلي المستخدم: `ColumnTransformer` داخل `Pipeline`، وطريقة الضبط والتقسيم.
- قيم مأخوذة حرفياً من `reports/metrics.json` و`reports/training_summary.json`.
- خلايا قابلة للتنفيذ تقرأ هذه الملفات وتعرض الأشكال الموجودة فقط.

## طريقة التشغيل

```powershell
python -m pip install -r requirements.txt
python scripts/build_arabic_guide.py
python scripts/verify_arabic_guide.py
```

افتح الدفاتر من داخل جذر المستودع؛ الخلية الأولى في كل دفتر تضيف جذر المستودع إلى `sys.path` حتى تعمل من أي دليل فرعي.

## سياسة الصدق

- لا توجد نتائج مختلقة: إذا كان ملف أو شكل غير موجود، يُقال ذلك صراحةً.
- المقاييس عبر مشاريع مختلفة ليست قابلة للمقارنة المباشرة؛ راجع `05_Model_Comparison`.
- المصطلحات التقنية تبقى بالإنجليزية لتطابق الكود والتوثيق الرسمي.

## المراجع

- [سجل البيانات](../DATASET_REGISTRY.md)
- [دليل الخوارزميات](../00_ML_Algorithms_Guide/README.md)
- [حالة المشروع](../PROJECT_STATUS.md)
