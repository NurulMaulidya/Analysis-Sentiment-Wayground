# Referensi perintah Wayground

Jalankan perintah dari direktori proyek. Untuk meninjau model yang sudah terkunci, audit yang tersedia, atau tampilan web, mulai dari blok yang sesuai.

## Verifikasi model dan hasil yang tersedia

```powershell
python -m pipeline.scraper --audit-existing
python -m pipeline.validate_final_dataset
python -m scripts.experiment_config_loader
python -m scripts.reproducibility_test
python -m scripts.final_pipeline_audit
```

## Bangun hasil eksperimen untuk versi data yang digunakan

Gunakan perintah ini ketika memperbarui penelitian dari snapshot yang sudah diseleksi. Eksperimen 1–2 memakai split dan label yang berlaku pada saat pengujian.

```powershell
python -m pipeline.run_pipeline --stop-after 5
python -m scripts.experiments.experiment_1_split
python -m scripts.experiments.experiment_2_threshold
python -m scripts.experiments.run_experiment_final
```

Setelah keputusan parameter didokumentasikan di konfigurasi, kunci hasil dengan `python -m scripts.lock_final_config --run-dir <folder-run>`. Isi `<folder-run>` dengan folder run eksperimen yang telah diperiksa. Perintah training dan visualisasi di bawah memakai konfigurasi terkunci.

```powershell
python -m scripts.train_final_model
python -m pipeline.tfidf_analysis
python -m pipeline.per_aspect_analysis
python -m scripts.evaluate_oof_generalization
python -m scripts.reproducibility_test
python -m scripts.learning_curve_analysis
python -m scripts.viz_final_results
python -m scripts.viz_ovo_ovr
python -m scripts.visualisasi_final_pca_tsne_svm_2d
```

Jika nilai ambang aktif diubah, perbarui Stage 3–5 sebelum meneruskan ke Eksperimen 3–7. Gunakan [Panduan model](BUKU_PANDUAN_MODEL.md) untuk memeriksa ruang lingkup setiap pengujian.

## Jalankan web

Pada terminal backend, jalankan `python -m backend.app`. Terminal frontend menjalankan `npm run dev` dari folder `frontend`. Vite meneruskan permintaan API ke port 5001 secara bawaan.
