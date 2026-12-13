# Cek Stroke: dashboard deteksi dini risiko stroke

Dashboard Streamlit untuk Final Project Data Mining dan Visualisasi B (SS234522), Departemen Statistika ITS, Kelompok 5.
Judul proyek: *Perbandingan Model Klasifikasi dan Metode Penanganan Ketidakseimbangan Kelas untuk Deteksi Dini Risiko Stroke*.

Semua angka di dashboard dibuat ulang dari CSV dengan langkah yang sama persis seperti notebook
`FP_DMV_Stroke_026_033_070.ipynb`, lalu dicek otomatis (127 angka, toleransi ±0,001).

## Menjalankan di laptop
```bash
pip install -r requirements.txt
streamlit run app.py
```
Buka http://localhost:8501.

## Membuat ulang `app_data/` (opsional)
`app_data/` sudah berisi semua hasil, jadi langkah ini hanya perlu kalau datanya berubah.
```bash
pip install -r requirements.txt statsmodels scikit-posthocs
python prep/prep.py     # ±3 menit
python prep/check.py    # membandingkan dengan angka notebook
```

## Deploy ke Streamlit Community Cloud
1. Upload seluruh folder ini ke repository GitHub. Minimal yang ikut: `app.py`, `ui.py`, `content.py`, `model_io.py`,
   `views/`, `app_data/`, `assets/`, `.streamlit/`, `requirements.txt`. Folder `prep/` tidak dibutuhkan saat aplikasi berjalan.
2. Di share.streamlit.io pilih **New app**, lalu pilih repository dan branch. Main file path: `app.py`.
3. Di **Advanced settings**, pilih Python 3.12 atau 3.13.
4. Klik **Deploy**.

**Penting:** versi `scikit-learn==1.6.1` dan `imbalanced-learn==0.13.0` di `requirements.txt` jangan diubah.
Model `.joblib` disimpan dengan versi itu, dan versi itu juga yang memberi hasil sama dengan notebook di Colab.

## Struktur
| Bagian | Isi |
|---|---|
| `app.py` | menu samping (`st.navigation`) |
| `ui.py` | warna, CSS, komponen (banner, kartu KPI, insight, dsb.), template Plotly, format angka Indonesia |
| `content.py` | **semua teks**: nama tampil variabel, penjelasan, analogi, rekomendasi, nama tim. Edit kalimat di sini. |
| `model_io.py` | memuat model final dan menghitung prediksi serta faktor pendorong untuk halaman Cek Risiko |
| `views/` | satu file per halaman |
| `app_data/` | hasil analisis siap pakai (.parquet, .json, .joblib) |
| `assets/` | foto, logo, `CREDITS.md` |
| `prep/` | `prep.py` (pembuat `app_data/`), `check.py` (pemeriksa angka), dataset CSV |

## Halaman
| Menu | Halaman | Foto banner | Rumusan masalah |
|---|---|---|---|
| Mulai | Beranda | otak_ekg | semua |
| Kenali Data | Profil Pasien | perawat_pasien | 1 |
| | Siapa yang Lebih Berisiko? | alat_bantu | 2 |
| | Merapikan Data | rumah_sakit | 1 |
| Mengajari Komputer | Data Timpang | mri_grid | 3 |
| | Perbandingan Model | dokter_ct | 4 |
| | Simulasi Sensitivitas Alarm | otak_ekg | 4 |
| | Faktor Penting | mri_tanda | 5 |
| Coba Sendiri | Cek Risiko | perawat_pasien | – |
| Tentang | Kesimpulan & Rekomendasi | rumah_sakit | semua |
| | Metodologi | dokter_ct | – |
| | Lihat Data | mri_grid | – |
| | Tim | alat_bantu | – |

Halaman yang bersebelahan di menu tidak pernah memakai foto yang sama. Kalau sebuah foto dihapus dari `assets/`,
banner otomatis berganti menjadi gradien hijau–biru dengan garis EKG.

## Perbedaan dengan notebook dan catatan
- **Random Forest.** Di scikit-learn versi baru (≥ 1.7), RandomizedSearchCV memilih `max_features=0.5`, bukan `sqrt`
  seperti di notebook, sehingga hasil uji RF berbeda. Karena itu `prep.py` memakai scikit-learn 1.6.1 dan mengunci
  parameter RF ke hasil notebook (`n_estimators=300, max_depth=8, min_samples_leaf=20, max_features="sqrt"`).
  Dengan pengaturan ini semua angka sama dengan notebook.
- **Angka EDA yang di notebook dibaca dari grafik** (misalnya kuartil glukosa ±196 vs ±115) di dashboard dihitung
  langsung dari data: kuartil atas glukosa pasien stroke 196,7 mg/dL dan pasien tidak stroke 112,8 mg/dL.
- **Dataset.** Dataset tidak bisa diunduh langsung dari Kaggle di lingkungan pembuatan, jadi dipakai salinan publik yang
  identik. Isinya sudah dicocokkan dengan notebook: 5.110 baris, statistik deskriptif sama persis, dan hasil model sama.
- **Kontribusi faktor di Cek Risiko** dihitung dari Logistic Regression: koefisien × (nilai pasien − rata-rata data latih).
  Peluang risikonya sendiri dari Random Forest final.
- **Foto** disediakan kelompok. Sumber dan lisensinya perlu dilengkapi di `assets/CREDITS.md` sebelum dashboard dipublikasikan.
  Logo rumah sakit pada foto gedung sudah dipotong.
