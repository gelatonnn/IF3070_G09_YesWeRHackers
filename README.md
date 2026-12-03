# IF3070 — G09 YesWeRHackers

Tugas Besar 2 Dasar Inteligensi Artifisial. Proyek ini mengimplementasikan model klasifikasi dan regresi dari awal dengan NumPy. scikit-learn digunakan untuk validasi, metrik, dan pembanding.

| Tugas | Tujuan dan model final | Validasi lokal |
| --- | --- | --- |
| [Klasifikasi](classification.ipynb) | Memprediksi probabilitas situs phishing dengan CSLS Exponential KNN, L1-NCA, dan aproksimasi kernel Nyström. Notebook juga membandingkan Decision Tree, Naive Bayes, dan Logistic Regression. | ROC AUC out-of-fold 5-fold **0,993091** |
| [Regresi](regression.ipynb) | Memprediksi rating keseluruhan pemain sepak bola dengan regresi Structured Group L2. Notebook juga membandingkan OLS, Ridge, Lasso, dan Elastic Net. | RMSE nested CV 5×3 **0,346142** dan RMSE holdout **0,350027** |

## Struktur repositori

| Folder | Isi |
| --- | --- |
| [`src/`](src/) | Implementasi model dalam [klasifikasi](src/classification/) dan [regresi](src/regression/) |
| [`data/`](data/) | Data latih, data uji, dan templat submission untuk masing-masing tugas |
| [`output/`](output/) | Plot, model terlatih, status preprocessing, dan CSV prediksi |
| [`docs/`](docs/) | Ruang untuk dokumentasi tambahan |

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
