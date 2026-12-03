# IF3070 — G09 YesWeRHackers

Tugas Besar 2 Dasar Inteligensi Artifisial. Proyek ini mengimplementasikan model klasifikasi dan regresi dari awal dengan NumPy. scikit-learn digunakan untuk validasi, metrik, dan pembanding.

| Tugas | Tujuan dan model final | Validasi lokal |
| --- | --- | --- |
| [Klasifikasi](classification.ipynb) | Memprediksi probabilitas situs phishing dengan CSLS Exponential KNN, L1-NCA, dan aproksimasi kernel Nyström. Notebook juga membandingkan Decision Tree, Naive Bayes, dan Logistic Regression. | ROC AUC out-of-fold 5-fold **0,993091** |
| [Regresi](regression.ipynb) | Memprediksi rating keseluruhan pemain sepak bola dengan regresi Structured Group L2. Notebook juga membandingkan OLS, Ridge, Lasso, dan Elastic Net. | RMSE nested CV 5×3 **0,346142** dan RMSE holdout **0,350027** |

## Struktur repositori

```text
IF3070_G09_YesWeRHackers/
├── data/
│   ├── classification/
│   │   ├── sample_submission.csv
│   │   ├── test.csv
│   │   └── train.csv
│   └── regression/
│       ├── sample_submission.csv
│       ├── test.csv
│       └── train.csv
├── docs/
│   └── .gitkeep
├── output/
│   ├── classification/
│   │   ├── bonus/
│   │   │   ├── confusion_matrices.png
│   │   │   ├── cost_vs_threshold.png
│   │   │   ├── dtl_tree_topn_all.png
│   │   │   ├── dtl_tree.png
│   │   │   ├── lr_contour.gif
│   │   │   ├── nb_feature_graph.png
│   │   │   ├── optimizers.png
│   │   │   └── sklearn_comparison.png
│   │   ├── classification_eda.png
│   │   ├── classification_error_analysis.png
│   │   ├── classification_preprocessing_state.pkl
│   │   ├── csls_knn_model.pkl
│   │   └── submission.csv
│   └── regression/
│       ├── regression_eda.png
│       ├── regression_error_analysis.png
│       ├── regression_model.pkl
│       ├── regression_optimizer_comparison.png
│       ├── regression_preprocessing_state.pkl
│       ├── regression_sklearn_comparison.png
│       └── submission.csv
├── src/
│   ├── classification/
│   │   ├── __init__.py
│   │   ├── knn.py
│   │   ├── logistic.py
│   │   ├── naive_bayes.py
│   │   └── tree.py
│   ├── regression/
│   │   ├── __init__.py
│   │   ├── linear.py
│   │   └── structured.py
│   └── _serialization.py
├── .gitignore
├── classification.ipynb
├── README.md
├── regression.ipynb
└── requirements.txt
```

## Menjalankan notebook

Dari direktori root repositori, jalankan:

```powershell
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyterlab
```

Buka notebook yang sesuai, lalu jalankan sel secara berurutan dari atas. Notebook membaca data dari `data/<tugas>/` dan menulis hasil ke `output/<tugas>/`. Di Colab, gunakan root repositori sebagai direktori kerja dan pasang dependensi dari `requirements.txt` sebelum menjalankan sel.

## Submission Kaggle

- [CSV klasifikasi](output/classification/submission.csv)
- [CSV regresi](output/regression/submission.csv)

Skor pada tabel berasal dari evaluasi lokal. Skor leaderboard tersedia pada submission tim di Kaggle.
