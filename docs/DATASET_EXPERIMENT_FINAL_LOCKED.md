# Dataset eksperimen yang dikunci untuk model aktif

Snapshot ini mendeskripsikan model **20261127_231215**. Sumber angka dan checksum ada di [best_config.json](../output/experiments/best_config.json) dan [validasi dataset](../output/audit/final_dataset_validation.json).

| Partisi Stage 5 | Baris | Positif | Netral | Negatif | Label pakar |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dataset final | 2.772 | 1.801 | 543 | 428 | 294 |
| Development | 2.216 | 1.441 | 434 | 341 | 243 |
| Holdout | 556 | 360 | 109 | 87 | 51 |

- Dataset final ada di [stage3_final_labeled.csv](../data/pipeline_output/stage3_final_labeled.csv). Kolom masukan adalah `processed_text` dan kolom label adalah `sentiment_label_final`.
- [Development](../data/pipeline_output/stage5_split/development.csv) dan [holdout](../data/pipeline_output/stage5_split/holdout.csv) merupakan partisi resmi. [Metadata Stage 5](../data/pipeline_output/stage5_split/split_metadata.json) mencatat seed 42, stratifikasi, serta identitas berkas.
- Untuk model ini, 294 anotasi pakar terintegrasi. Sebanyak 266 label sama dan 28 diperbarui. Enam ulasan pakar berada di luar kohort setelah filter bahasa. [Ringkasan integrasi](../output/audit/expert_label_summary.json)
- Profil preprocessing `skripsi-v3` dan ambang leksikon **0,0** tercatat di lock. Ambang dipilih dari anotasi pakar pada development. Holdout disisihkan untuk penilaian model final.

Jika teks, label, atau aturan seleksi berubah, simpan versi data baru. Cocokkan checksum, hasil eksperimen, konfigurasi, dan evaluasi dengan versi data yang dipakai di laporan.
