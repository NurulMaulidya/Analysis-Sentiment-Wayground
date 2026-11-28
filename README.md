# Sentiment Analysis Wayground

## Evaluasi Efektivitas Pembelajaran Aplikasi Wayground Berdasarkan Analisis Sentimen Ulasan Pengguna Menggunakan SVM

Proyek penelitian skripsi untuk mengklasifikasikan sentimen ulasan pengguna aplikasi Wayground ke dalam tiga kelas — **negatif**, **netral**, dan **positif** — pada empat aspek pembelajaran.

---

## 📁 Struktur Proyek

```
Sentiment Analysis Wayground/
│
├── backend/                    # Flask REST API
│   ├── app.py                 # Entry point (port 5001)
│   ├── config.py              # Konfigurasi (imports from shared)
│   ├── database_models.py     # SQLAlchemy models
│   ├── ml_engine.py           # ML Engine
│   ├── enhanced_api.py        # Enhanced API blueprint
│   ├── api/
│   │   └── analysis.py       # Analysis blueprint
│   └── services/
│       ├── preprocessing_service.py
│       ├── aspect_service.py
│       └── prediction_service.py   # Uses final_pipeline.joblib
│
├── frontend/                  # React + Vite + Tailwind
│   ├── src/
│   │   ├── components/       # Header, Sidebar, DataTable
│   │   ├── pages/            # 27 page components
│   │   ├── services/api.js   # API calls
│   │   └── context/         # Analysis & Pipeline context
│   └── vite.config.js
│
├── shared/                    # SINGLE SOURCE OF TRUTH
│   ├── final_config.py        # KONFIGURASI FINAL TERKUNCI
│   ├── preprocessing.py       # 7-stage preprocessing
│   ├── lexicon.py            # InSet Lexicon labeling
│   └── constants.py          # Constants
│
├── pipeline/                  # ML Pipeline Scripts
│   ├── scraper.py            # Google Play scraping
│   ├── clean_data.py         # Deduplication
│   ├── labeling.py           # InSet Lexicon labeling
│   ├── aspect_detection.py   # Aspect detection
│   ├── train_svm.py          # SVM training
│   ├── predict.py            # Prediction script
│   └── run_pipeline.py       # Pipeline runner
│
├── models/
│   └── final/
│       ├── final_pipeline.joblib    # Pipeline inferensi aktif
│       └── metadata.json            # Identitas model dan dataset
│
├── data/
│   └── pipeline_output/
│       ├── stage1_scraped.csv          # Ulasan lolos seleksi scraping
│       ├── stage2_preprocessed_all.csv # Hasil tujuh tahap preprocessing
│       ├── stage2_preprocessed_new.csv # Ulasan lolos cleaning
│       ├── stage3_labeled.csv          # Labeled
│       ├── stage3_final_labeled.csv    # CANONICAL DATASET
│       ├── stage4_aspects.csv         # With aspects
│       └── stage5_split/
│           ├── development.csv        # 2.216 ulasan
│           ├── holdout.csv            # 556 ulasan
│           └── split_metadata.json
│
├── scripts/
│   ├── train_final_model.py      # Final model training
│   └── experiments/              # 7 experiment scripts
│       ├── experiment_1_split.py
│       ├── experiment_2_threshold.py
│       ├── experiment_3_tfidf.py
│       ├── experiment_4_svm.py
│       ├── experiment_5_class_imbalance.py
│       ├── experiment_6_ovo_ovr.py
│       └── experiment_7_regularization.py
│
├── output/
│   └── experiments/
│       ├── best_config.json
│       ├── final_model_evaluation.json
│       ├── final_classification_report.json
│       └── runs/                      # Bukti eksperimen yang dirujuk oleh lock
│
├── archive/                    # Archived files
│   ├── legacy/                # Legacy production files
│   ├── experiments/            # Experiment data
│   ├── models/                 # Legacy models
│   └── backups/                # Backup files
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🎯 Aspek Pembelajaran

| Aspek | Definisi | Kata Kunci |
|-------|----------|------------|
| **Kemudahan Akses** | Kemudahan masuk, membuka, mengakses konten | login, offline, koneksi, loading, lemot |
| **Gamifikasi** | Unsur permainan sebagai pendorong motivasi | poin, ranking, kompetisi, reward, seru |
| **Materi/Konten** | Kualitas dan kelengkapan konten | soal, kuis, pembahasan, latihan, bank soal |
| **Performa Teknis** | Stabilitas dan keandalan aplikasi | error, crash, lag, bug, hang |

---

## Scraping, preprocessing, dan cleaning

Periode penelitian mencakup **1 Januari 2024 sampai 30 Juni 2026**, termasuk kedua tanggal dalam WIB. Rentang ini mencakup ulasan sebelum dan sesudah perubahan nama Quizizz menjadi Wayground pada aplikasi Google Play `com.quizizz_mobile`. [Pengumuman resmi Wayground](https://help.wayground.com/support/solutions/articles/158000403867-quizizz-is-now-wayground-what-s-changing-and-what-s-not)

Scraper mengambil seluruh halaman yang tersedia dengan locale Indonesia, memeriksa rating dan bahasa, kemudian memfilter periode. Setelah itu scraper mengecek konten mentah kosong dan teks mentah duplikat. Pemeriksaan teks mentah mengabaikan kapitalisasi dan perbedaan spasi, dengan tanda baca tetap diperhitungkan. Cleaning dijalankan sesudah tujuh tahap preprocessing dan memeriksa isi `processed_text`. Kedua tahap mempertahankan kemunculan pertama dari teks yang sama dalam urutan sumber. Dua baris dengan `reviewId` yang sama dipertahankan selama teks pada tahap terkait berbeda.

Jalankan dari root proyek untuk membangun ulang data penelitian dari snapshot lokal dan menyimpan hasilnya di folder run terpisah.

```powershell
$run = "output/runs/wayground-20240101-20260630"
python -m pipeline.scraper --rebuild-from-raw --output-dir "$run/scraping"
python -m pipeline.scraper --audit-existing --output-dir "$run/scraping"
python -m pipeline.run_pipeline --input "$run/scraping/02_data_akhir.csv" --output-dir "$run/preprocessing" --stop-after 2
```

Untuk pengambilan baru dari Google Play gunakan `python -m pipeline.scraper --output-dir "$run/scraping"` dengan nama run tersendiri. Mode snapshot menggunakan data yang telah melewati validasi bahasa. Mode Google Play juga mencatat keputusan rating dan bahasa serta statistik pagination dan retry.

Terminal menampilkan statistik per tahap, cakupan tanggal, dan lokasi file audit. Jalankan `python pipeline/scraper.py --audit-existing` untuk memeriksa data tersimpan dan mengekspor ulang baris yang dikeluarkan dari audit lokal.

Untuk menjalankan preprocessing dan cleaning secara terpisah dari PowerShell:

```powershell
python shared/preprocessing.py
python pipeline/clean_data.py
```

Hasil seleksi default disimpan di `data/data_terhapus` dengan subfolder `scraping`, `preprocessing`, dan `cleaning`. Setiap subfolder memuat `00_indeks_file.csv`, satu CSV per alasan atau tahap, dan `semua.csv`. Untuk output terpisah, subfolder `data_terhapus` mengikuti lokasi output run. Audit mempertahankan teks, ID ulasan, dan nomor baris sumber. Baris duplikat mencantumkan baris yang dipertahankan.

Ringkasan preprocessing menghitung teks terisi, perubahan teks, teks yang menjadi kosong, dan jumlah token pada ketujuh tahap. Arsip preprocessing berisi kandidat kosong beserta tahap pertama teks menjadi kosong. Cleaning mencatat penghapusan aktual, sehingga kandidat preprocessing dan hasil cleaning kosong merujuk pada baris yang sama. Pada rebuild dari snapshot bahasa, indeks scraping menandai riwayat penolakan rating dan bahasa sebagai tidak tersedia.

| Artefak run | Isi |
|---|---|
| `02_data_akhir_dedup.csv` | Hasil filter periode sebelum pengecekan kosong dan duplikat mentah. Nama lama dipertahankan untuk kompatibilitas. |
| `02_data_akhir.csv` | Ulasan yang lolos seleksi scraping dan siap dipreproses. |
| `03_data_audit_scraping.csv` dan `03_ringkasan_seleksi_scraping.csv` | Keputusan per baris dan rekonsiliasi jumlah pada seleksi scraping. |
| `stage2_preprocessed_all.csv` dan `stage2_seleksi_preprocessing.csv` | Semua hasil preprocessing dan jejak ketujuh tahap, termasuk posisi saat teks pertama kali kosong. |
| `stage2_audit_cleaning.csv` dan `stage2_ringkasan_cleaning.csv` | Keputusan cleaning berdasarkan `processed_text` serta baris pembanding bagi duplikat. |
| `stage2_preprocessed_new.csv` | Data setelah cleaning yang digunakan sebagai masukan pelabelan. |
| `scraping_manifest.json` dan `stage2_manifest.json` | Sumber, checksum, periode atau versi berkas preprocessing, dan jumlah baris. |

Profil aktif `skripsi-v3` mempertahankan urutan tujuh tahap dari `skripsi-v2`. Tambahan aturan di `data/normalization_dict_v3.json` memperbaiki ejaan dan mempertahankan konteks seperti `jaringan bagus`. Negasi mencakup frasa seperti `tidak user friendly`. Stemming mempertahankan bentuk seperti `berguna` dan `perbaikan` agar tetap dapat dibedakan dari `guna` dan `baik`. `processed_clauses` menyimpan batas klausa untuk penskoran. CLI dan API mengikuti `preprocessing_version` pada artefak model, termasuk `skripsi-v2` untuk model historis dan `baseline-v1` untuk artefak tanpa versi.

Setelah aturan berubah, `python -m pipeline.run_pipeline --from-stage 2 --stop-after 5` memperbarui hasil preprocessing, cleaning, label, dan analisis aspek dari snapshot lokal. Stage 5 mempertahankan partisi lama bagi ulasan yang masih lolos cleaning. Ulasan yang baru lolos masuk development, dengan versi baru dari `reviewId` holdout tetap mengikuti partisi holdout.

Audit berikut menghasilkan inventaris per entri, ringkasan cakupan, contoh tiap tahap, serta kandidat anotasi berdasarkan ulasan tanpa bobot atau dengan bobot yang saling meniadakan.

```powershell
$inputFile = "output/runs/wayground-20240101-20260630/scraping/02_data_akhir.csv"
$run = "output/runs/wayground-20240101-20260630-preprocessing-v2"
python -m pipeline.run_pipeline --input $inputFile --output-dir "$run/preprocessing" --stop-after 2
python -m scripts.audit_preprocessing --input $inputFile --output-dir "$run/sesudah"
```

## 🔧 Instalasi

### Backend

```bash
cd backend
pip install -r requirements.txt
python app.py
# Server: http://127.0.0.1:5001
```

### Frontend

```bash
cd frontend
npm install
npm run dev
# Server: http://localhost:5173
```

---

## 📊 Model Final

### Konfigurasi

| Komponen | Parameter | Nilai |
|----------|-----------|-------|
| **TF-IDF** | max_features | 2000 |
| | ngram_range | (1, 2) |
| | sublinear_tf | True |
| | min_df | 1 |
| | max_df | 0.90 |
| **SVM** | kernel | linear |
| | C | 2.0 |
| | gamma | scale |
| | class_weight | None |
| | strategy | OneVsOneClassifier |
| **Split** | train:test | 80:20 |
| | random_state | 42 |
| | stratify | True |
| | CV folds | 5 |

### Model Path

```
models/final/final_pipeline.joblib  # CANONICAL MODEL
```

Model memakai TF-IDF maksimum 5.000 fitur unigram–bigram, random oversampling, dan SVM linear OvO dengan `C=2,0`. Konfigurasi dipilih dari Eksperimen 3–7 pada run `20261127_230207_498702` dengan CV development Stage 5. Oversampling berjalan setelah TF-IDF saat fit pada data latih. Eksperimen 7 mempertahankan `C=2,0` dan mencatat gap 13,77 poin persentase.

### Evaluasi generalisasi dan regularisasi

```powershell
python -m scripts.evaluate_oof_generalization
python -m scripts.regularization_comparison
python -m scripts.experiments.experiment_generalization_gap
```

Perintah pertama memverifikasi konfigurasi terkunci, mengukur Macro F1 OOF pada split development Stage 5, dan membaca metrik holdout yang sudah tersimpan jika identitas dataset, split, serta konfigurasi cocok. TF-IDF dipelajari pada bagian latih setiap fold.

Perintah kedua membandingkan konfigurasi terkunci dengan pencarian regularisasi melalui nested cross-validation pada development. Seleksi di fold dalam mensyaratkan Macro F1 dan F1 Netral minimal setara baseline serta gap latih–validasi lebih kecil. Fold luar mengukur kinerja pada baris di luar pencarian setiap fold. Laporan memuat metrik seluruh development dan subset berlabel pakar. Kandidat yang lolos seleksi development penuh disimpan di folder run berversi beserta hasil perbandingannya. Kedua perintah menyimpan laporan JSON dan ringkasan CSV di `output/experiments`.

Eksperimen 7 menguji perubahan `C` dengan konfigurasi Eksperimen 3–6. Ambang gap 3 poin persentase ditampilkan sebagai diagnostik. Perbandingan kandidat dengan `C` referensi mempertimbangkan Macro F1, F1 Netral, dan rata-rata gap latih–validasi pada fold yang sama.

Eksperimen target gap membandingkan baseline dengan TF-IDF kata, karakter, kombinasi keduanya, dan reduksi dimensi. SVM linear diuji dengan regularisasi dan bobot kelas. Opsi `--expanded` menambahkan pembobotan label pakar dan dua profil fitur. Pencarian parameter berjalan pada fold dalam. Fold luar mengukur gap, Macro F1, F1 Netral, dan cakupan fitur. Target kurang dari 3 poin persentase juga mensyaratkan kualitas OOF keseluruhan dan OOF pakar minimal setara baseline. Laporan dan model kandidat disimpan dalam direktori run yang tercetak di terminal. Gunakan `python -m pipeline.predict --model <path-joblib> --text "ulasan"` untuk uji inferensi lokal.

Laporan OOF mencatat metrik prediksi model serta metrik operasional yang menghitung ulasan tanpa fitur sebagai kesalahan. Split Stage 5 menempatkan versi dengan `reviewId` yang sama di partisi yang sama. Bila teks mentah dan kunci ulasan tetap identik, pembaruan label atau preprocessing mempertahankan keanggotaan partisi. Template `anotasi_prioritas_development.csv` berisi ulasan development untuk ditinjau pakar. Evaluasi kandidat yang independen memerlukan ulasan berlabel pakar dari luar cohort development.

### InSet asli dengan evaluasi pakar

```powershell
python -m scripts.experiments.experiment_inset_expert
python -m scripts.experiments.experiment_inset_expert --evaluate-holdout
```

Eksperimen ini memakai salinan InSet asli di `data/lexicon/inset_original`. Kunci dicocokkan dengan profil preprocessing aktif. Jika beberapa entri menghasilkan kunci yang sama dengan polaritas sama, bobot terkecil secara absolut dipakai. Kunci dengan polaritas bertentangan dikeluarkan dan tercatat dalam manifest. Frasa yang kehilangan konteks saat menyusut menjadi satu kata juga dikeluarkan. Ambang Netral mengikuti `NEUTRAL_THRESHOLD` di konfigurasi final (0,0 untuk skor total).

Perintah pertama menyimpan `label_inset` dan `label_pakar` berdampingan untuk semua ulasan. Model TF-IDF + SVM belajar dari label InSet pada development dan mengecualikan seluruh ulasan pakar beserta kecocokan ID, teks mentah, serta teks hasil preprocessing. Perbandingan development menilai InSet dan SVM pada ulasan pakar yang sama. Perintah kedua menggunakan model eksperimen tersimpan untuk mengevaluasi ulasan pakar holdout. Ulasan yang tidak dapat diprediksi SVM dihitung sebagai kesalahan. Laporan holdout yang cocok digunakan kembali pada pemanggilan berikutnya.

Semua artefak eksperimen disimpan di `output/experiments/runs/inset-expert-*`. Metrik CV pada label otomatis mengukur kesesuaian SVM dengan InSet. Metrik pakar menilai kesesuaian kedua metode dengan anotasi manusia. Ulasan pakar historis sudah pernah digunakan pada audit atau evaluasi proyek, sehingga konfirmasi independen memerlukan anotasi baru, khususnya untuk kelas Netral.

---

## 📝 Preprocessing (7 Tahap)

```
1. Cleaning          → Hapus emoji, URL, angka, tanda baca
2. Case Folding     → Ubah ke huruf kecil
3. Tokenizing       → Pecah menjadi token
4. Normalisasi      → Ganti slang dengan kata baku
5. Negation Handle  → Gabung tidak+bagus → tidak_bagus
6. Stopword Removal → Hapus kata umum Indonesia
7. Stemming         → Kurangi ke bentuk dasar (Sastrawi)
```

---

## 🚀 API Endpoints

### Inference Only (No Training)

| Method | Endpoint | Deskripsi |
|--------|----------|-----------|
| GET | `/api/v1/health` | Health check |
| GET | `/api/v1/stats` | Dashboard statistics |
| GET | `/api/v1/distribution` | Sentiment distribution |
| POST | `/api/v1/upload` | Upload dataset |
| POST | `/api/v1/preprocess` | Preprocess text(s) |
| POST | `/api/v1/aspects` | Detect aspects |
| POST | `/api/v1/predict` | Predict sentiment |
| POST | `/api/v1/evaluate` | Evaluate with ground truth |
| GET | `/api/v1/config` | Get model config |

**Catatan:** Training endpoint (`POST /api/v1/train`) dinonaktifkan untuk menjaga reproducibility.

---

## 📈 Dataset

### Tahap Penyusutan Data

| Tahap | Jumlah | Persentase |
|-------|--------|------------|
| Input setelah seleksi scraping | 3.116 | 100% |
| Teks terisi setelah preprocessing | 3.068 | 98,46% |
| Valid untuk pemodelan setelah cleaning | 2.772 | 88,96% |

### Distribusi Label Sentimen

| Sentimen | Jumlah | Persentase |
|----------|--------|------------|
| Positif | 1.801 | 64,97% |
| Netral | 543 | 19,59% |
| Negatif | 428 | 15,44% |

---

## 📊 Hasil Model Final

Evaluasi model `20261127_231215` pada 556 ulasan holdout resmi Stage 5 dengan label campuran leksikon dan pakar.

| Metrik | Nilai |
|--------|-------|
| **Accuracy** | **91,55%** |
| **Macro F1** | **87,92%** |
| Macro Precision | 87,89% |
| Macro Recall | 87,97% |
| Error Rate | 8,45% |

### Metrik Per-Kelas

| Kelas | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|-----------|---------|
| Positif | 96,37% | 95,83% | 96,10% | 360 |
| Netral | 77,88% | 80,73% | 79,28% | 109 |
| Negatif | 89,41% | 87,36% | 88,37% | 87 |

---

## Uji coba ekspansi lexicon pada Stage 3

Stage 3 memakai `data/lexicon/lexicon_positive.tsv` dan `data/lexicon/lexicon_negative.tsv`, dengan 523 entri kata dan frasa per polaritas. Perbandingan `skripsi-v2` dan `skripsi-v3`, termasuk pengaruh frasa baru, tersimpan di `output/runs/perbaikan-preprocessing-lexicon-20261127`. Audit versi 500 entri tersedia di `output/runs/audit-kamus-aktif-500-20261124`.

Jalankan pipeline lengkap dari snapshot scraping lokal dengan `python -m pipeline.run_pipeline`. Runner mengintegrasikan label pakar, membangun split dari dataset aktif, memvalidasi konfigurasi TF-IDF + SVM terkunci dengan cross-validation pada development, lalu melatih dan mengaudit model terhadap holdout Stage 5. Stage 8 merangkum label otomatis yang dihitung dari teks masing-masing aspek. Untuk menjalankan Stage 3 saja dari hasil preprocessing yang sudah ada, gunakan `python -m pipeline.run_pipeline --from-stage 3 --stop-after 3`.

Jalankan dari direktori proyek setelah preprocessing dan cleaning. Stage 3 menghasilkan label otomatis, lalu integrasi memilih label pakar untuk ulasan yang cocok.

```powershell
python -m pipeline.labeling
python -m pipeline.integrate_expert_labels
```

Integrasi mencoba pencocokan berdasarkan `reviewId`, teks asli yang sama setelah normalisasi, lalu padanan terverifikasi di `dataset/padanan_pakar_terverifikasi.json`. Setiap padanan memeriksa nomor dan teks di formulir pakar serta `reviewId` dan teks di Stage 3. Audit `output/audit/expert_label_integration.csv` menampilkan pasangan teks, alasan pencocokan, dan ulasan yang berstatus `Excluded by scraping` berdasarkan audit scraping untuk dataset yang sama. Ringkasan jumlah dan checksum input disimpan di `output/audit/expert_label_summary.json`.

Untuk `DROP_LANGUAGE`, audit integrasi mencatat kode dan skor deteksi scraper serta putusan pemeriksaan teks di `dataset/tinjauan_bahasa_ulasan_pakar.json`. Putusan berlaku jika `reviewId` dan teks ulasan cocok. Kasus lain tercatat `Belum ditinjau`. Skor `0.8` untuk `en_heuristic` adalah nilai tetap dari aturan scraper.

Eksperimen berikut membandingkan kamus aktif, InSet, OOV, dan gabungannya pada ulasan yang sama.

```powershell
python -m scripts.experiments.experiment_labeling_expansion --export-mode oov
```

Ekspansi InSet mengambil entri dari [InSet](https://github.com/fajri91/InSet) yang masih belum berbobot dalam korpus pengembangan. Ekspansi OOV memakai kandidat dengan petunjuk polaritas dan frekuensi minimal lima ulasan pengembangan. Ulasan pakar serta baris dengan ID atau teks yang sama dikecualikan dari pemilihan kandidat. Keempat mode memakai ambang kanonik 0,0 dari Eksperimen 2.

Hasil eksperimen InSet dan OOV disimpan di `output/runs/labeling-expansion-500-v2`. Terminal dan `ringkasan_hasil_labeling.txt` menampilkan mode dengan Macro F1 pakar tertinggi, perubahan metrik terhadap baseline dalam poin persentase, jumlah koreksi dan kesalahan baru, serta lokasi ekspor. Opsi `--export-mode` memilih mode yang disimpan ke CSV eksperimen. Folder `output/runs/labeling-expansion-v2` memuat hasil eksperimen yang memakai kamus sebelum kurasi. Uji eksploratori tambahan dengan penyaringan kata fungsi dan istilah domain dapat disimpan pada folder terpisah.

```powershell
python -m scripts.experiments.experiment_labeling_expansion --filter-inset-domain --output-dir output/runs/labeling-expansion-500-domain-v2
```

---

## Eksperimen TF-IDF dan SVM

Jalankan `python -m scripts.experiments.experiment_1_split` untuk membandingkan 70%, 80%, dan 90% dari bagian latih setiap fold development dengan anggota fold validasi yang sama. Konfigurasi pembanding bawaan berasal dari `best_config.json`. Jalankan `python -m scripts.experiments.experiment_2_threshold` untuk membandingkan threshold dengan label pakar yang berada di development. Hasil kedua eksperimen adalah diagnostik pada split Stage 5 yang sudah ditetapkan.

Eksperimen 2 menetapkan ambang aktif `T=0,0`. Gunakan `--configured-threshold 0.5` untuk melaporkan selisih terhadap ambang historis. Setelah ambang kanonik berubah, jalankan pipeline dari Stage 3 sampai Stage 5, eksperimen 3–7, penguncian konfigurasi, lalu training dan visualisasi.

Jalankan `python -m scripts.experiments.run_experiment_final` setelah Stage 3 selesai. Eksperimen 3–7 memakai development split Stage 5 dan menyimpan hasil di `output/experiments/runs/<run_id>/artifacts`. Manifest dan log merekam identitas dataset dan split. Opsi `--from` dan `--only` memakai kembali artefak pendahulu dari run yang cocok dengan identitas tersebut. Hasil ini adalah kandidat penelitian. Konfigurasi dan model final tetap mengikuti artefak yang sudah dikunci.

Jalankan `python -m scripts.lock_final_config` untuk menyimpan snapshot pengaturan final, jumlah data dan split aktif, serta skor CV pada development di `output/experiments/best_config.json`. Parameter model diambil dari `shared/final_config.py`. Run eksperimen terbaru yang cocok dicatat sebagai bukti kandidat. Gunakan `--run-dir` untuk merujuk ke satu run secara eksplisit.

Jalankan `python -m scripts.reproducibility_test` untuk membandingkan tiga pelatihan sementara dengan prediksi tersimpan dan model aktif pada holdout resmi Stage 5. Sumber konfigurasinya adalah lock aktif, dan seluruh pelatihan menggunakan development. [Laporan reproduksibilitas](output/experiments/reproducibility_test_final.json)

Panduan yang diperbarui tersedia di [docs](docs/README.md). Lokasi berkas historis yang dipindahkan tercatat di [manifest arsip](archive/backups/rapikan-proyek-20261128/manifest.json).

## 📋 Pipeline Alur

```
Dataset setelah seleksi scraping (3.116 ulasan)
    ↓
Preprocessing dan cleaning → 2.772 ulasan
    ↓
Pelabelan leksikon terkurasi dan integrasi label pakar
    ↓
Aspect Detection
    ↓
Split Stage 5 (2.216 development dan 556 holdout)
    ↓
TF-IDF (maks. 5.000 fitur, unigram dan bigram)
    ↓
Random oversampling pada data latih
    ↓
SVM (linear, C = 2, OvO)
    ↓
Evaluation
    ↓
final_pipeline.joblib
```

---

## 📁 Archive Structure

File lama dipindahkan ke `archive/`:

```
archive/
├── legacy/                     # Legacy production files
│   ├── FINAL_RESEARCH_SPECIFICATION/
│   ├── _archive_original/
│   ├── scripts_archive/
│   └── tests_archive/
├── experiments/               # Experiment data
├── models/                    # Legacy models
│   ├── svm_model_latest.pkl
│   ├── vectorizer_latest.pkl
│   └── stage6_model_archived/
└── backups/                   # Backup files
```

---

## ⚠️ Catatan Penting

1. **Training vs Inference:** Website ini adalah sistem inference. Model sudah dilatih dan dikunci.
2. **Tidak ada GridSearchCV di runtime:** Website tidak melakukan hyperparameter tuning.
3. **TF-IDF hanya `transform`:** Website tidak melakukan `fit` atau `fit_transform`.
4. **Canonical Model:** Hanya `models/final/final_pipeline.joblib` yang digunakan untuk inference.

---

## 📄 Lisensi

Proyek ini dibuat untuk keperluan penelitian skripsi.
