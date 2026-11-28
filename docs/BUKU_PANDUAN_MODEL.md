# Panduan model TF-IDF dan SVM Wayground

Ikuti [referensi perintah](QUICK_REFERENCE.md) untuk reproduksi pipeline, eksperimen, dan visualisasi. [Spesifikasi dataset](DATASET_EXPERIMENT_FINAL_LOCKED.md) mencatat partisi yang dipakai untuk model aktif.

## Urutan penetapan model

| Uji | Data | Keputusan model aktif |
| --- | --- | --- |
| Porsi latih per fold | Development dan fold validasi yang sama | 90% dari bagian latih per fold terbaik dalam uji sensitivitas. Split Stage 5 tetap 2.216 dan 556. |
| Ambang Netral | 243 anotasi pakar di development | Ambang 0,0 |
| TF-IDF | 5 fold development, 120 kandidat | Batas 5.000 fitur, n-gram (1, 2), TF sublinear aktif, min_df 1, max_df 0,9 |
| SVM | 5 fold development, 96 kandidat | Kernel linear dan C = 2 |
| Penyeimbangan kelas | 5 fold development, lima metode | Random oversampling pada bagian latih tiap fold |
| Multiclass | 5 fold development | OvO, berdasarkan Macro F1 CV |
| Regularisasi | Development, delapan nilai C | C = 2 dipertahankan. Gap berpasangan 13,77 poin persentase. Kandidat dengan gap di bawah target menghasilkan Macro F1 yang lebih rendah. |

[Bukti terkunci](../output/experiments/best_config.json) menunjuk ke run Eksperimen 3–7 beserta checksum. Tab **Penelitian & Evaluasi → TF-IDF & SVM** menampilkan kandidat dan keputusan per tahap. Eksekusi `python -m scripts.experiment_config_loader` untuk membaca bukti kandidat yang terkunci.

## Artefak dan verifikasi

- [Model inferensi](../models/final/final_pipeline.joblib) memuat vectorizer, sampler, dan classifier. [Metadata model](../models/final/metadata.json) mencatat versi preprocessing dan identitas data latih.
- [Evaluasi final](../output/experiments/final_model_evaluation.json) dan [prediksi holdout](../output/experiments/final_holdout_predictions.csv) berasal dari partisi Stage 5.
- `python -m scripts.reproducibility_test` melatih tiga pipeline sementara pada development dengan konfigurasi yang dikunci. Pemeriksaan mencakup kecocokan prediksi antarrun, model aktif, dan prediksi yang tersimpan untuk holdout Stage 5. [Laporan reproduksibilitas](../output/experiments/reproducibility_test_final.json)
- CLI `python -m pipeline.predict` dan backend menggunakan artefak inferensi yang sama. Web menampilkan cakupan saat ulasan kosong atau berada di luar kosakata.

Macro F1 pada holdout campuran leksikon dan pakar mencapai **87,92%**. Macro F1 validasi silang development mencapai **85,43%**. Untuk pelaporan terhadap anotasi manusia, sebutkan subset pakar dan jumlah contoh per kelas.
