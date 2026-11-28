# Pemecahan masalah Wayground

| Gejala | Pemeriksaan |
| --- | --- |
| Jumlah baris atau checksum berbeda | Bandingkan dataset final, split Stage 5, dan `best_config.json`. Periksa versi preprocessing, kamus, dan laporan integrasi pakar untuk run yang dimaksud. |
| Eksperimen pendahulu belum ditemukan | Gunakan `python -m scripts.experiments.run_experiment_final`. Runner mengatur urutan dan menyimpan artefak pada folder run. |
| Hasil dengan nama sama menunjukkan angka berbeda | Periksa lokasi run dan checksum pada `experiment_verification` di lock. Gunakan hasil dari run yang dicatat untuk model aktif. |
| Holdout berbeda saat uji reproduksibilitas | Jalankan skrip terbaru dengan `python -m scripts.reproducibility_test`. Skrip memverifikasi identitas dan urutan prediksi sebelum menjalankan tiga pelatihan sementara. |
| Analisis TF-IDF gagal memeriksa kecocokan fitur | Periksa metadata model, identitas development, dan konfigurasi terkunci sebelum mengulang analisis. `python -m pipeline.tfidf_analysis` memakai vectorizer dari pipeline final. |
| Web gagal membaca hasil penelitian | Cocokkan dataset Stage 3, metadata Stage 5, artefak terkunci, dan versi model pada evaluasi final. Periksa respons API dan log backend. |
| Ulasan unggahan dikecualikan | Periksa panel **Cakupan unggahan** untuk status teks kosong, duplikat, fitur TF-IDF yang dikenal, dan label aktual. |

Untuk rincian perintah, buka [referensi cepat](QUICK_REFERENCE.md). Untuk membaca berkas historis, lihat [manifest arsip](../archive/backups/rapikan-proyek-20261128/manifest.json).
