"""Semua teks, label, dan kamus. Edit di sini tanpa menyentuh kode halaman."""

# ---------------------------------------------------------------- nama tampil
VAR = {"age": "Usia", "avg_glucose_level": "Kadar glukosa", "bmi": "BMI", "gender": "Gender",
       "hypertension": "Hipertensi", "heart_disease": "Penyakit jantung", "ever_married": "Status menikah",
       "work_type": "Jenis pekerjaan", "Residence_type": "Tempat tinggal", "smoking_status": "Status merokok",
       "stroke": "Stroke", "age_group": "Kelompok usia"}
UNIT = {"age": "Usia (tahun)", "avg_glucose_level": "Kadar glukosa (mg/dL)", "bmi": "BMI (kg/m²)"}
CAT = {
    "gender": {"Male": "Laki-laki", "Female": "Perempuan", "Other": "Lainnya"},
    "ever_married": {"Yes": "Pernah menikah", "No": "Belum menikah"},
    "work_type": {"Private": "Swasta", "Self-employed": "Wiraswasta", "Govt_job": "PNS", "children": "Anak-anak",
                  "Never_worked": "Belum pernah bekerja"},
    "Residence_type": {"Urban": "Kota", "Rural": "Desa"},
    "smoking_status": {"never smoked": "Tidak pernah merokok", "formerly smoked": "Mantan perokok",
                       "smokes": "Perokok aktif", "Unknown": "Tidak diketahui"},
    "hypertension": {"0": "Tidak hipertensi", "1": "Hipertensi"},
    "heart_disease": {"0": "Tidak ada penyakit jantung", "1": "Ada penyakit jantung"},
}
CAT_VARS = ["heart_disease", "hypertension", "ever_married", "work_type", "smoking_status", "gender", "Residence_type"]
AGE_GROUPS = ["0 - <2", "2 - <5", "5 - <12", "12 - <18", "18 - <30", "30 - <45", "45 - <60", "60+"]
AGE_LABEL = {g: g.replace(" - <", "–<") + ("" if g == "60+" else "") + " th" for g in AGE_GROUPS}

MODEL = {"LR": "Logistic Regression", "DT": "Decision Tree", "RF": "Random Forest", "KNN": "KNN", "XGB": "XGBoost"}
MODEL_ORDER = ["RF", "LR", "DT", "XGB", "KNN"]
RS = {"Baseline": "Tanpa penanganan", "ClassWeight": "Class weight", "RandomOS": "Random Oversampling",
      "SMOTE": "SMOTE", "Borderline-SMOTE": "Borderline-SMOTE", "ADASYN": "ADASYN"}
RS_ORDER = ["Baseline", "ClassWeight", "RandomOS", "SMOTE", "Borderline-SMOTE", "ADASYN"]
METRIC = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "recall": "Recall", "precision": "Precision",
          "specificity": "Specificity", "f1": "F1", "f2": "F2", "mcc": "MCC", "accuracy": "Akurasi"}

# fitur hasil one-hot pipeline LR -> nama tampil
LR_FEAT = {
    "num__age": "Usia", "num__avg_glucose_level": "Kadar glukosa", "num__bmi": "BMI",
    "cat__gender_Female": "Perempuan", "cat__gender_Male": "Laki-laki", "cat__gender_Other": "Gender lainnya",
    "cat__ever_married_Yes": "Pernah menikah",
    "cat__work_type_Govt_job": "Pekerjaan: PNS", "cat__work_type_Never_worked": "Pekerjaan: belum pernah bekerja",
    "cat__work_type_Private": "Pekerjaan: swasta", "cat__work_type_Self-employed": "Pekerjaan: wiraswasta",
    "cat__work_type_children": "Pekerjaan: anak-anak", "cat__Residence_type_Urban": "Tinggal di kota",
    "cat__smoking_status_Unknown": "Merokok: tidak diketahui", "cat__smoking_status_formerly smoked": "Mantan perokok",
    "cat__smoking_status_never smoked": "Tidak pernah merokok", "cat__smoking_status_smokes": "Perokok aktif",
    "bin__hypertension": "Hipertensi", "bin__heart_disease": "Penyakit jantung",
}

# ---------------------------------------------------------------- kamus variabel
KAMUS = [
    ("gender", "Gender", "Kategorik", "Jenis kelamin pasien", "Male, Female, Other"),
    ("age", "Usia", "Numerik", "Usia pasien dalam tahun (bayi dicatat desimal)", "0,08 – 82"),
    ("hypertension", "Hipertensi", "Biner", "1 jika pasien punya tekanan darah tinggi", "0, 1"),
    ("heart_disease", "Penyakit jantung", "Biner", "1 jika pasien punya penyakit jantung", "0, 1"),
    ("ever_married", "Status menikah", "Kategorik", "Pernah menikah atau belum", "Yes, No"),
    ("work_type", "Jenis pekerjaan", "Kategorik", "Jenis pekerjaan pasien", "Private, Self-employed, Govt_job, children, Never_worked"),
    ("Residence_type", "Tempat tinggal", "Kategorik", "Tinggal di kota atau desa", "Urban, Rural"),
    ("avg_glucose_level", "Kadar glukosa", "Numerik", "Rata-rata kadar gula darah (mg/dL)", "55,1 – 271,7"),
    ("bmi", "BMI", "Numerik", "Indeks massa tubuh (kg/m²); 201 data kosong", "10,3 – 97,6"),
    ("smoking_status", "Status merokok", "Kategorik", "Kebiasaan merokok", "never smoked, formerly smoked, smokes, Unknown"),
    ("stroke", "Stroke", "Biner (target)", "1 jika pasien pernah mengalami stroke", "0, 1"),
]

# ---------------------------------------------------------------- rumusan masalah
RM = [
    ("Karakteristik data", "Bagaimana karakteristik data pasien dan sebaran kasus stroke pada dataset?",
     "Hanya 4,9% pasien yang stroke; BMI kosong diisi, bukan dibuang.", "views/profil.py"),
    ("Perbedaan pasien", "Bagaimana perbedaan karakteristik antara pasien stroke dan non-stroke?",
     "Pasien stroke jauh lebih tua dan lebih sering punya penyakit penyerta.", "views/risiko.py"),
    ("Data timpang", "Metode penanganan ketidakseimbangan kelas apa yang paling sesuai untuk setiap model?",
     "Berbeda untuk tiap model; tidak ada satu cara terbaik.", "views/timpang.py"),
    ("Model terbaik", "Model mana yang paling baik mendeteksi pasien stroke setelah tuning hyperparameter dan threshold?",
     "Random Forest: 39 dari 50 pasien stroke tertangkap.", "views/model.py"),
    ("Faktor penting", "Variabel apa yang paling berkontribusi dalam prediksi stroke?",
     "Usia, disusul kadar glukosa, penyakit jantung, dan hipertensi.", "views/faktor.py"),
]

RESAMPLING_CARDS = [
    ("Baseline", "block", "Tanpa penanganan apa pun. Dipakai sebagai pembanding."),
    ("Random Oversampling", "content_copy", "Data pasien stroke <b>digandakan secara acak</b> sampai jumlahnya seimbang."),
    ("SMOTE", "scatter_plot", "Membuat pasien stroke <b>tiruan</b> di antara dua pasien stroke yang mirip."),
    ("Borderline-SMOTE", "border_style", "Seperti SMOTE, tetapi fokus pada pasien stroke yang <b>mirip pasien tidak stroke</b>."),
    ("ADASYN", "blur_on", "Pasien stroke yang <b>dikelilingi banyak pasien tidak stroke</b> dibuatkan tiruan lebih banyak."),
    ("Class weight", "balance", "Data tidak ditambah, tetapi <b>kesalahan menebak pasien stroke diberi bobot lebih berat</b>."),
]

MODEL_CARDS = [
    ("LR", "calculate", "Menghitung <b>skor risiko</b> dari setiap informasi, lalu mengubahnya menjadi peluang.",
     "Mudah dijelaskan: tiap informasi punya bobot yang bisa dibaca."),
    ("DT", "account_tree", "Bertanya <b>ya/tidak secara berurutan</b>, seperti dokter yang memeriksa satu per satu.",
     "Aturannya bisa digambar seperti diagram alur."),
    ("RF", "forest", "Ratusan pohon keputusan bertanya dengan cara berbeda, lalu <b>memilih lewat voting</b>.",
     "Lebih stabil karena kesalahan satu pohon ditutup pohon lain."),
    ("KNN", "groups", "Melihat <b>pasien lain yang paling mirip</b>, lalu mengikuti mayoritasnya.",
     "Sederhana, tetapi kesulitan saat pasien stroke sangat sedikit."),
    ("XGB", "trending_up", "Pohon dibuat bertahap; setiap pohon baru <b>memperbaiki kesalahan</b> pohon sebelumnya.",
     "Sering kuat di data tabel, tetapi setelannya banyak."),
]

METRIC_CARDS = [
    ("Recall", "Dari semua pasien stroke, berapa yang <b>berhasil ditangkap</b>. Paling penting di sini.", "recall"),
    ("Precision", "Dari semua pasien yang <b>dicurigai</b> stroke, berapa yang benar-benar stroke.", "precision"),
    ("Specificity", "Dari semua pasien tidak stroke, berapa yang <b>benar dinyatakan aman</b>.", "specificity"),
    ("F2", "Gabungan recall dan precision, dengan recall <b>ditimbang lebih berat</b> karena pasien terlewat lebih berbahaya.", "f2"),
    ("MCC", "Skor keseimbangan dari −1 sampai 1 yang memakai keempat kotak hasil. <b>0 = sama dengan asal tebak</b>.", "mcc"),
    ("PR-AUC & ROC-AUC", "Kemampuan <b>mengurutkan</b> pasien dari yang paling berisiko, tanpa batas tebakan.", "auc"),
]

REKOMENDASI = [
    ("Usia lanjut dengan penyakit penyerta paling berisiko",
     "Prioritaskan skrining pada pasien usia lanjut, terutama yang punya hipertensi, penyakit jantung, atau gula darah tinggi."),
    ("Recall 78%, precision 17%",
     "Pakai model sebagai alat bantu skrining awal, bukan diagnosis. Pasien yang ditandai diperiksa lebih lanjut; keputusan tetap di tangan tenaga medis."),
    ("RF, LR, dan XGBoost setara secara statistik",
     "Pakai Logistic Regression berdampingan karena odds ratio-nya mudah dijelaskan ke tenaga medis."),
    ("Hanya 50 pasien stroke di data uji",
     "Tambah kasus stroke dan variabel klinis (kolesterol, riwayat obat, aktivitas fisik), lalu uji pada data rumah sakit di Indonesia."),
]

KETERBATASAN = [
    ("Cakupan data", "database", ["Data publik Kaggle, bukan pasien Indonesia; pola bisa berbeda.",
                                  "Hanya 50 pasien stroke di data uji, jadi hasil masih bisa bergeser.",
                                  "1.544 status merokok tidak diketahui."]),
    ("Metode dan model", "model_training", ["Precision masih rendah (12–17%): banyak alarm palsu.",
                                            "Hasil menunjukkan keterkaitan, bukan sebab-akibat.",
                                            "Uji Nemenyi memakai skor CV yang tidak sepenuhnya saling bebas."]),
    ("Pengembangan", "rocket_launch", ["Tambah informasi klinis: kolesterol, riwayat obat, aktivitas fisik.",
                                       "Validasi pada data rumah sakit di Indonesia.",
                                       "Data jangka panjang untuk melihat urutan kejadian."]),
]

TIM = [("TA", "Tamara Ayu Sheika Hafida", "5003241026"), ("HE", "Habnal'ula Ezmam", "5003241033"),
       ("HB", "Hasna Bekti Novitasari", "5003241070")]
DOSEN = [("NA", "Neni Alya Firdausanti, S.Si., M.Stat., Ph.D."), ("RN", "Rahmatin Nur Amalia, S.Stat., M.Si.")]
