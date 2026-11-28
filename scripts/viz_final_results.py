from __future__ import annotations

import json
import re
import sys
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path
from shutil import copy2

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# CONFIGURATION
# ============================================================
# Root project, dataset canonical, dan artefak model diambil dari
# shared/final_config.py supaya visualisasi ini tidak pernah mengarah ke
# path berbeda dari yang dipakai pipeline dan training.

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.run_pipeline import STAGE4, STAGE5_HOLDOUT, read_auto, sha256
from pipeline.tfidf_analysis import load_fitted_pipeline
from scripts.learning_curve_analysis import OUTPUT_PATH as LEARNING_CURVE_PATH
from scripts.experiments.common import load_development_cohort, load_locked_experiment

from shared.final_config import (  # noqa: E402
    FINAL_PIPELINE_PATH,
    FINAL_PREDICTIONS_PATH,
    FINAL_CONFUSION_MATRIX_PATH,
    FINAL_EVALUATION_PATH,
    LABEL_COLUMN,
    TEXT_COLUMN,
    matches_training_identity,
    model_configuration_sha256,
    verify_best_config_agrees,
)

MODEL_PATH = Path(FINAL_PIPELINE_PATH)

EXPERIMENTS_DIR = (
    PROJECT_ROOT
    / "output"
    / "experiments"
)

# Artefak hasil akhir (dipakai untuk visualisasi model final).
HOLDOUT_PREDICTIONS_PATH = Path(FINAL_PREDICTIONS_PATH)
CONFUSION_MATRIX_PATH = Path(FINAL_CONFUSION_MATRIX_PATH)
FINAL_EVALUATION_JSON_PATH = Path(FINAL_EVALUATION_PATH)

LABEL_ORDER = [
    "negatif",
    "netral",
    "positif",
]
SENTIMENT_LABEL_COLUMN = LABEL_COLUMN

RATING_ORDER = [1, 2, 3, 4, 5]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "output"
    / "visualizations"
)

def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_locked_experiments(lock: dict, identity: dict) -> dict:
    sources = {
        1: EXPERIMENTS_DIR / "experiment_1_split_results.json",
        2: EXPERIMENTS_DIR / "experiment_2_threshold.json",
    }
    results = {number: load_json(path) for number, path in sources.items()}
    for number, result in results.items():
        if result.get("input_identity") != identity:
            raise ValueError(f"Artefak Eksperimen {number} berasal dari dataset atau split berbeda: {sources[number]}")
    for number in range(3, 8):
        _, results[number] = load_locked_experiment(lock, number, identity)
    split_config = results[1]["configuration"]
    if any(split_config.get(key) != lock["model"][key] for key in ("tfidf", "svm")):
        raise ValueError("Pembanding Eksperimen 1 berbeda. Jalankan python -m scripts.experiments.experiment_1_split.")
    return results


def load_split_results(data: dict) -> list[dict]:
    """Eksperimen 1 - sensitivitas ukuran data latih pada development."""
    rows = []
    for row in data.get("results", []):
        train_ratio = int(round(float(row["train_ratio"]) * 100))
        test_ratio = int(round(float(row["test_ratio"]) * 100))
        rows.append(
            {
                "split": f"{train_ratio}:{test_ratio}",
                "macro_f1": float(row["cv_f1_macro_mean"]),
            }
        )
    return rows


def load_threshold_results(data: dict) -> list[dict]:
    """Eksperimen 2 - distribusi label development per threshold lexicon."""
    rows = []
    for row in data.get("results", []):
        distribution = row.get("development_distribution", row.get("distribution", {}))
        rows.append(
            {
                "threshold": float(row["threshold"]),
                "positive": int(distribution.get("Positif", {}).get("count", 0)),
                "neutral": int(distribution.get("Netral", {}).get("count", 0)),
                "negative": int(distribution.get("Negatif", {}).get("count", 0)),
            }
        )
    return rows


def load_tfidf_results(data: dict) -> list[tuple]:
    """Experiment 3 - konfigurasi TF-IDF (max_features, n-gram, sublinear)."""
    rows = []
    for row in data.get("results", []):
        ngram = row.get("ngram_range", [1, 1])
        if isinstance(ngram, str):
            ngram = json.loads(ngram.replace("'", '"'))
        ngram_label = (
            f"{int(ngram[0])}-{int(ngram[-1])} gram"
            if ngram[0] != ngram[-1]
            else "1-gram"
        )
        rows.append(
            (
                int(row["max_features"]),
                ngram_label,
                bool(row["sublinear_tf"]),
                float(row["cv_f1_mean"]),
            )
        )
    return rows


def load_imbalance_results(data: dict) -> list[tuple]:
    """Experiment 5 - penanganan class imbalance."""
    return [
        (str(row["method"]), float(row["cv_macro_f1_mean"]))
        for row in data.get("results", [])
    ]


def load_ovo_ovr_results(data: dict) -> list[tuple]:
    """Experiment 6 - One-vs-One vs One-vs-Rest."""
    rows = []
    for row in data.get("strategies", []):
        strategy = str(row.get("strategy", "")).upper()
        f1 = row.get("cv_f1_macro_mean", row.get("mean_f1_macro"))
        if f1 is None:
            continue
        rows.append((strategy, float(f1)))
    return rows


def load_regularization_results(data: dict) -> list[tuple]:
    """Experiment 7 - sensitivitas regularisasi terhadap C."""
    rows = []
    for row in data.get("results", []):
        rows.append(
            (
                float(row["C"]),
                float(row["train_f1"]),
                float(row["cv_f1_mean"]),
                float(row["train_cv_gap"]),
            )
        )
    return rows


def load_svm_kernel_results(data: dict) -> list[tuple]:
    """Experiment 4 - perbandingan kernel SVM."""
    best_per_kernel: dict[str, float] = {}
    for row in data.get("results", []):
        kernel = str(row.get("kernel", "")).lower()
        score = row.get("cv_f1_mean")
        if kernel and score is not None:
            best_per_kernel[kernel] = max(
                best_per_kernel.get(kernel, 0.0), float(score)
            )
    return sorted(best_per_kernel.items())


# ============================================================
# HELPERS
# ============================================================

CHART_EXPLANATIONS = {
    "01_distribusi_rating.png": "Menunjukkan jumlah ulasan pada setiap rating pengguna Google Play.",
    "02_distribusi_sentimen.png": "Menunjukkan distribusi 3 kelas sentimen pada dataset canonical.",
    "03_distribusi_sebelum_sesudah_validasi.png": "Membandingkan label awal dan label hasil validasi pakar pada baris yang sama-sama masuk subset validasi.",
    "04_split_comparison.png": "Membandingkan Macro F1 pada beberapa ukuran data latih dengan fold validasi development yang sama.",
    "05_threshold_sensitivity.png": "Menunjukkan distribusi label development saat threshold lexicon berubah.",
    "06_tfidf_max_features.png": "Menunjukkan Macro F1 cross-validation terbaik untuk setiap jumlah fitur TF-IDF yang diuji.",
    "07_tfidf_ngram.png": "Membandingkan performa terbaik untuk konfigurasi unigram, bigram, dan trigram TF-IDF.",
    "08_tfidf_sublinear.png": "Membandingkan performa TF-IDF dengan dan tanpa sublinear term frequency.",
    "09_svm_kernel_comparison.png": "Membandingkan Macro F1 cross-validation terbaik dari kernel SVM yang diuji.",
    "10_svm_c_comparison.png": "Menunjukkan pengaruh nilai C terhadap Macro F1 cross-validation pada regularisasi SVM.",
    "11_imbalance_comparison.png": "Membandingkan strategi penanganan ketidakseimbangan kelas berdasarkan Macro F1 cross-validation.",
    "12_ovo_vs_ovr.png": "Membandingkan strategi multiclass One-vs-One dan One-vs-Rest berdasarkan Macro F1 cross-validation.",
    "13_confusion_matrix.png": "Menunjukkan jumlah prediksi benar dan salah pada holdout final untuk setiap pasangan kelas aktual dan prediksi.",
    "14_classification_report.png": "Menampilkan Precision, Recall, dan F1-score setiap kelas pada holdout final.",
    "15_precision_recall_f1.png": "Membandingkan Precision, Recall, dan F1-score antar kelas pada holdout final.",
    "16_train_vs_cv.png": "Membandingkan Macro F1 training dan cross-validation pada ukuran data latih penuh di setiap fold development.",
    "17_holdout_performance.png": "Menampilkan Accuracy dan Macro F1 model final pada holdout resmi Stage 5 yang tidak digunakan untuk pemilihan model.",
    "18_roc_auc.png": "Menunjukkan kemampuan diskriminasi model final pada holdout menggunakan decision function SVM; AUC mendekati 1 menunjukkan pemisahan kelas yang lebih baik.",
    "19_wordcloud_positif.png": "Menampilkan kata yang paling dominan pada ulasan berlabel positif; ukuran kata menunjukkan frekuensi relatif.",
    "20_wordcloud_netral.png": "Menampilkan kata yang paling dominan pada ulasan berlabel netral; ukuran kata menunjukkan frekuensi relatif.",
    "21_wordcloud_negatif.png": "Menampilkan kata yang paling dominan pada ulasan berlabel negatif; ukuran kata menunjukkan frekuensi relatif.",
    "22_word_frequency.png": "Menampilkan 20 kata yang paling sering muncul pada seluruh ulasan setelah preprocessing.",
    "23_ngram.png": "Menampilkan 15 bigram yang paling sering muncul untuk melihat pasangan kata yang dominan.",
    "24_aspect_distribution.png": "Menunjukkan jumlah ulasan yang teridentifikasi pada setiap aspek pembelajaran yang dianalisis.",
    "25_aspect_sentiment.png": "Menunjukkan komposisi sentimen positif, netral, dan negatif pada aspek-aspek utama.",
    "26_learning_curve_svm.png": "Menunjukkan perubahan Macro F1 training dan cross-validation ketika porsi data latih pada tiap fold development ditambah; grafik ini bersifat diagnostik dan tidak menggunakan holdout.",
}

def add_chart_explanation(filename: str):
    explanation = CHART_EXPLANATIONS.get(filename)
    if not explanation:
        return
    fig = plt.gcf()
    fig.subplots_adjust(bottom=max(0.22, fig.subplotpars.bottom))
    fig.text(
        0.5, 0.035,
        "Keterangan: " + explanation,
        ha="center", va="bottom",
        fontsize=9, wrap=True,
    )
    fig.text(
        0.5, 0.008,
        "Sumber: Hasil eksperimen dan evaluasi model Sentiment Analysis Wayground",
        ha="center", va="bottom",
        fontsize=8,
    )

def _format_plot_value(value, filename):
    """Format nilai anotasi agar mudah dibaca sesuai jenis grafik."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)

    integer_charts = {
        "01_distribusi_rating.png",
        "02_distribusi_sentimen.png",
        "03_distribusi_sebelum_sesudah_validasi.png",
        "05_threshold_sensitivity.png",
        "24_aspect_distribution.png",
        "25_aspect_sentiment.png",
    }

    if filename in integer_charts:
        return f"{value:,.0f}".replace(",", ".")

    # Grafik metrik/model ditampilkan 4 desimal agar tidak kehilangan
    # informasi eksperimen, misalnya 0.7601 bukan hanya 0.76.
    return f"{value:.4f}"


def _annotate_bars(filename):
    """Tambahkan nilai pada semua bar yang relevan."""
    ax = plt.gca()

    if filename in {
        "13_confusion_matrix.png",
    }:
        return

    for container in ax.containers:
        # BarContainer memiliki patch Rectangle.
        patches = getattr(container, "patches", None)
        if not patches:
            continue

        labels = []
        for patch in patches:
            try:
                value = (
                    patch.get_height()
                    if abs(patch.get_height()) >= abs(patch.get_width())
                    else patch.get_width()
                )
            except Exception:
                continue

            labels.append(_format_plot_value(value, filename))

        if not labels:
            continue

        # Bar vertikal maupun horizontal ditangani oleh bar_label.
        try:
            ax.bar_label(
                container,
                labels=labels,
                padding=3,
                fontsize=9,
                label_type="edge",
            )
        except Exception:
            # Fallback manual jika versi matplotlib tidak mendukung
            # konfigurasi tertentu.
            for patch, label in zip(patches, labels):
                width = patch.get_width()
                height = patch.get_height()
                x = patch.get_x() + width / 2
                y = patch.get_y() + height

                if abs(width) > abs(height):
                    ax.text(
                        patch.get_x() + width + 0.01 * max(abs(width), 1),
                        patch.get_y() + height / 2,
                        label,
                        ha="left",
                        va="center",
                        fontsize=9,
                    )
                else:
                    ax.text(
                        x,
                        y,
                        label,
                        ha="center",
                        va="bottom",
                        fontsize=9,
                    )


def _annotate_lines(filename):
    """Tambahkan nilai pada titik grafik garis yang jumlahnya wajar."""
    ax = plt.gca()

    # ROC memiliki ratusan titik. Nilai AUC sudah tersedia di legenda,
    # sehingga tidak diberi label per titik agar grafik tidak rusak.
    if filename == "18_roc_auc.png":
        return

    for line in ax.lines:
        x = line.get_xdata()
        y = line.get_ydata()

        # Garis random pada ROC dan garis dengan terlalu banyak titik
        # tidak diberi anotasi per titik.
        if len(x) == 0 or len(x) > 20:
            continue

        label = line.get_label()
        if label == "Random" or label.startswith("_"):
            continue

        for xi, yi in zip(x, y):
            if not np.isfinite(yi):
                continue

            ax.annotate(
                _format_plot_value(yi, filename),
                (xi, yi),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )


def annotate_plot_values(filename):
    """
    Menambahkan nilai numerik pada grafik tanpa mengubah data.

    Grafik teks/wordcloud tidak dipaksa diberi angka karena tidak memiliki
    satu nilai numerik per elemen visual. Confusion matrix sudah memiliki
    anotasi sel sendiri.
    """
    bar_charts = {
        "01_distribusi_rating.png",
        "02_distribusi_sentimen.png",
        "03_distribusi_sebelum_sesudah_validasi.png",
        "04_split_comparison.png",
        "07_tfidf_ngram.png",
        "08_tfidf_sublinear.png",
        "09_svm_kernel_comparison.png",
        "11_imbalance_comparison.png",
        "12_ovo_vs_ovr.png",
        "14_classification_report.png",
        "15_precision_recall_f1.png",
        "16_train_vs_cv.png",
        "17_holdout_performance.png",
        "24_aspect_distribution.png",
        "25_aspect_sentiment.png",
    }

    line_charts = {
        "05_threshold_sensitivity.png",
        "06_tfidf_max_features.png",
        "10_svm_c_comparison.png",
        "26_learning_curve_svm.png",
    }

    if filename in bar_charts:
        _annotate_bars(filename)

    if filename in line_charts:
        _annotate_lines(filename)


def save_plot(filename: str):
    # Nilai numerik ditambahkan SEBELUM tight_layout agar tidak hilang
    # dan tidak tertutup oleh area keterangan di bawah grafik.
    annotate_plot_values(filename)
    add_chart_explanation(filename)

    plt.tight_layout(rect=[0, 0.10, 1, 1])

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_dataset(df):
    """
    Visualisasi dataset canonical.
    Tidak mengubah dataset.
    """

    print("[INFO] Membuat visualisasi dataset...")

    # ------------------------------------------------------------------
    # 1. Pastikan label_columns selalu terdefinisi
    # ------------------------------------------------------------------
    label_columns = []

    # Kandidat kolom label final
    final_candidates = [
        "sentiment_label_final",
        "sentiment_label",
        "label",
        "sentiment"
    ]

    for col in final_candidates:
        if col in df.columns and col not in label_columns:
            label_columns.append(col)

    # ------------------------------------------------------------------
    # 2. Distribusi rating
    # ------------------------------------------------------------------
    rating_candidates = [
        "score",
        "rating",
        "review_rating"
    ]

    rating_col = next(
        (col for col in rating_candidates if col in df.columns),
        None
    )

    if rating_col is not None:
        rating_counts = (
            pd.to_numeric(df[rating_col], errors="coerce")
            .dropna()
            .astype(int)
            .value_counts()
            .sort_index()
        )

        plt.figure(figsize=(8, 5))
        rating_counts.plot(kind="bar")

        plt.title("Distribusi Rating Pengguna")
        plt.xlabel("Rating")
        plt.ylabel("Jumlah Ulasan")
        plt.xticks(rotation=0)
        save_plot("01_distribusi_rating.png")

        print("[PASS] Distribusi rating")

    else:
        print("[WARNING] Kolom rating tidak ditemukan.")

    # ------------------------------------------------------------------
    # 3. Distribusi sentimen final
    # ------------------------------------------------------------------
    if label_columns:
        final_label_col = label_columns[0]

        sentiment_counts = (
            df[final_label_col]
            .astype(str)
            .str.strip()
            .str.lower()
            .value_counts()
        )

        # Urutan akademik yang konsisten
        order = ["positif", "netral", "negatif"]

        sentiment_counts = sentiment_counts.reindex(
            order,
            fill_value=0
        )

        plt.figure(figsize=(8, 5))
        sentiment_counts.plot(kind="bar")

        plt.title("Distribusi Sentimen Final")
        plt.xlabel("Sentimen")
        plt.ylabel("Jumlah Ulasan")
        plt.xticks(rotation=0)
        save_plot("02_distribusi_sentimen.png")

        print(
            f"[PASS] Distribusi sentimen menggunakan kolom: "
            f"{final_label_col}"
        )

    else:
        print(
            "[WARNING] Kolom sentimen final tidak ditemukan. "
            "Visualisasi sentimen dilewati."
        )

    # ------------------------------------------------------------------
    # 4. Distribusi sebelum/sesudah validasi
    # ------------------------------------------------------------------
    before_candidates = [
        "sentiment_label_before",
        "label_before",
        "sentiment_before",
        "label_awal",
        "sentiment_awal",
        "initial_label",
        "label_initial",
        "predicted_label",
        "sentiment_label"
    ]

    after_candidates = [
        # Prioritaskan hasil validasi pakar agar tidak tertukar dengan
        # label final canonical 3.060 baris.
        "expert_label",
        "sentiment_label_expert",
        "validated_label",
        "label_validated",
        "sentiment_label_after",
        "label_after",
        "sentiment_after",
        "label_final",
        "sentiment_final",
    ]

    before_col = next(
        (col for col in before_candidates if col in df.columns),
        None
    )

    after_col = next(
        (col for col in after_candidates if col in df.columns),
        None
    )

    if before_col is not None and after_col is not None:

        # Bandingkan label pada BARIS YANG SAMA-SAMA tervalidasi.
        # Jangan membandingkan 3.060 label awal dengan hanya ~288 label pakar,
        # karena hasilnya akan menyesatkan seperti grafik versi lama.
        before_series = (
            df[before_col]
            .astype(str)
            .str.strip()
            .str.lower()
        )
        after_series = (
            df[after_col]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        valid_mask = (
            df[after_col].notna()
            & after_series.isin(LABEL_ORDER)
            & before_series.isin(LABEL_ORDER)
        )

        validation_subset = df.loc[valid_mask].copy()
        if validation_subset.empty:
            warnings.warn(
                "Tidak ditemukan baris yang memiliki label awal dan label pakar. "
                "Grafik 03 dilewati."
            )
            return

        before_validated = before_series.loc[valid_mask]
        after_validated = after_series.loc[valid_mask]

        order = ["positif", "netral", "negatif"]

        comparison = pd.DataFrame({
            "Sebelum Validasi (subset pakar)": before_validated.value_counts().reindex(
                order, fill_value=0
            ),
            "Sesudah Validasi Pakar": after_validated.value_counts().reindex(
                order, fill_value=0
            ),
        })

        comparison.plot(
            kind="bar",
            figsize=(9, 5)
        )

        plt.title("Distribusi Label pada Subset Validasi Pakar")
        plt.xlabel("Sentimen")
        plt.ylabel("Jumlah Ulasan")
        plt.xticks(rotation=0)
        save_plot("03_distribusi_sebelum_sesudah_validasi.png")

        print(
            f"[PASS] Distribusi label subset validasi pakar "
            f"({before_col} -> {after_col}); n={len(validation_subset)}"
        )

    else:
        print(
            "[WARNING] Kolom label sebelum/sesudah validasi "
            "tidak tersedia pada dataset canonical."
        )
        print(
            "[INFO] Chart 3 dilewati agar tidak membuat data "
            "validasi secara fiktif."
        )

# ============================================================
# 04-12 EXPERIMENT VISUALIZATION
# ============================================================

def plot_experiments(experiments, final_c):

    # --------------------------------------------------------
    # 04. SPLIT
    # --------------------------------------------------------

    split_df = pd.DataFrame(
        load_split_results(experiments[1])
    )

    plt.figure(figsize=(8, 5))

    plt.bar(
        split_df["split"],
        split_df["macro_f1"],
    )

    plt.xlabel("Rasio Data Latih : Sisa pada Fold Latih")
    plt.ylabel("CV Macro F1")
    plt.title(
        "Sensitivitas Rasio Pembagian Data"
    )

    save_plot(
        "04_split_comparison.png"
    )

    # --------------------------------------------------------
    # 05. THRESHOLD
    # --------------------------------------------------------

    threshold_df = pd.DataFrame(
        load_threshold_results(experiments[2])
    )

    plt.figure(figsize=(9, 5))

    plt.plot(
        threshold_df["threshold"],
        threshold_df["positive"],
        marker="o",
        label="Positif",
    )

    plt.plot(
        threshold_df["threshold"],
        threshold_df["neutral"],
        marker="o",
        label="Netral",
    )

    plt.plot(
        threshold_df["threshold"],
        threshold_df["negative"],
        marker="o",
        label="Negatif",
    )

    plt.xlabel("Threshold Lexicon")
    plt.ylabel("Jumlah Ulasan Development")
    plt.title(
        "Sensitivitas Threshold Pelabelan Lexicon"
    )

    plt.legend()

    save_plot(
        "05_threshold_sensitivity.png"
    )

    # --------------------------------------------------------
    # 06. MAX FEATURES
    # --------------------------------------------------------

    tfidf_df = pd.DataFrame(
        load_tfidf_results(experiments[3]),
        columns=[
            "max_features",
            "ngram",
            "sublinear",
            "macro_f1",
        ],
    )

    best_features = (
        tfidf_df
        .groupby("max_features")["macro_f1"]
        .max()
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        best_features.index,
        best_features.values,
        marker="o",
    )

    # Tampilkan nilai Macro F1 pada setiap titik agar grafik dapat
    # dibaca tanpa harus memperkirakan nilai dari sumbu Y.
    ax = plt.gca()
    for x, y in zip(best_features.index, best_features.values):
        if pd.notna(y):
            ax.annotate(
                f"{float(y):.4f}",
                (x, y),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.xlabel("TF-IDF max_features")
    plt.ylabel("CV Macro F1 terbaik")
    plt.title(
        "Pengaruh Jumlah Fitur TF-IDF"
    )

    save_plot(
        "06_tfidf_max_features.png"
    )

    # --------------------------------------------------------
    # 07. N-GRAM
    # --------------------------------------------------------

    best_ngram = (
        tfidf_df
        .groupby("ngram")["macro_f1"]
        .max()
    )

    ordered_ngram = [
        "1-gram",
        "1-2 gram",
        "1-3 gram",
    ]

    best_ngram = best_ngram.reindex(
        ordered_ngram
    )

    plt.figure(figsize=(8, 5))

    plt.bar(
        best_ngram.index,
        best_ngram.values,
    )

    plt.xlabel("N-gram")
    plt.ylabel("CV Macro F1 terbaik")
    plt.title(
        "Pengaruh N-gram TF-IDF"
    )

    save_plot(
        "07_tfidf_ngram.png"
    )

    # --------------------------------------------------------
    # 08. SUBLINEAR TF
    # --------------------------------------------------------

    best_sublinear = (
        tfidf_df
        .groupby("sublinear")["macro_f1"]
        .max()
    )

    values = [
        best_sublinear.get(False, np.nan),
        best_sublinear.get(True, np.nan),
    ]

    plt.figure(figsize=(7, 5))

    plt.bar(
        ["False", "True"],
        values,
    )

    plt.xlabel("Sublinear TF")
    plt.ylabel("CV Macro F1 terbaik")
    plt.title(
        "Perbandingan Sublinear TF"
    )

    save_plot(
        "08_tfidf_sublinear.png"
    )

    # --------------------------------------------------------
    # 09. KERNEL SVM
    # --------------------------------------------------------

    # Data diambil langsung dari hasil Experiment 4.
    kernel_rows = load_svm_kernel_results(experiments[4])

    if kernel_rows:

        kernel_df = (
            pd.DataFrame(
                kernel_rows,
                columns=[
                    "kernel",
                    "macro_f1",
                ],
            )
            .groupby("kernel")["macro_f1"]
            .max()
        )

        plt.figure(figsize=(8, 5))

        plt.bar(
            kernel_df.index,
            kernel_df.values,
        )

        plt.xlabel("Kernel SVM")
        plt.ylabel("CV Macro F1 terbaik")
        plt.title(
            "Perbandingan Kernel SVM"
        )

        save_plot(
            "09_svm_kernel_comparison.png"
        )

    else:

        warnings.warn(
            "Data lengkap eksperimen kernel "
            "tidak ditemukan. Grafik 09 tidak dibuat "
            "agar tidak mengarang hasil."
        )

    # --------------------------------------------------------
    # 10. C
    # --------------------------------------------------------

    regularization_df = pd.DataFrame(
        load_regularization_results(experiments[7]),
        columns=[
            "C",
            "train_f1",
            "cv_f1",
            "gap",
        ],
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        regularization_df["C"],
        regularization_df["cv_f1"],
        marker="o",
    )

    # Tampilkan nilai CV Macro F1 untuk setiap nilai C.
    ax = plt.gca()
    for x, y in zip(
        regularization_df["C"],
        regularization_df["cv_f1"],
    ):
        if pd.notna(y):
            ax.annotate(
                f"{float(y):.4f}",
                (x, y),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    # Tandai konfigurasi final yang benar-benar dikunci.
    final_rows = regularization_df[
        np.isclose(
            pd.to_numeric(regularization_df["C"], errors="coerce"),
            final_c,
        )
    ]
    if not final_rows.empty:
        final_y = float(final_rows.iloc[0]["cv_f1"])
        ax.annotate(
            f"Final C={final_c:g}",
            (final_c, final_y),
            xytext=(10, -18),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=9,
            fontweight="bold",
        )

    plt.xlabel("C")
    plt.ylabel("CV Macro F1")
    plt.title(
        "Sensitivitas Regularisasi SVM terhadap C"
    )

    plt.xscale(
        "symlog",
        linthresh=0.01,
    )

    save_plot(
        "10_svm_c_comparison.png"
    )

    # --------------------------------------------------------
    # 11. IMBALANCE
    # --------------------------------------------------------

    imbalance_df = pd.DataFrame(
        load_imbalance_results(experiments[5]),
        columns=[
            "method",
            "macro_f1",
        ],
    )

    plt.figure(figsize=(9, 5))

    plt.bar(
        imbalance_df["method"],
        imbalance_df["macro_f1"],
    )

    plt.xticks(
        rotation=20,
        ha="right",
    )

    plt.xlabel("Metode imbalance")
    plt.ylabel("CV Macro F1")
    plt.title(
        "Perbandingan Penanganan Imbalance"
    )

    save_plot(
        "11_imbalance_comparison.png"
    )

    # --------------------------------------------------------
    # 12. OVO VS OVR
    # --------------------------------------------------------

    ovo_df = pd.DataFrame(
        load_ovo_ovr_results(experiments[6]),
        columns=[
            "method",
            "macro_f1",
        ],
    )

    plt.figure(figsize=(7, 5))

    plt.bar(
        ovo_df["method"],
        ovo_df["macro_f1"],
    )

    plt.xlabel("Strategi multiclass")
    plt.ylabel("CV Macro F1")
    plt.title(
        "Perbandingan One-vs-One dan One-vs-Rest"
    )

    save_plot(
        "12_ovo_vs_ovr.png"
    )


# ============================================================
# 13-17 FINAL MODEL
# ============================================================

def load_holdout_predictions(identity: dict) -> pd.DataFrame:
    """Cek jumlah dan urutan prediksi terhadap partisi holdout resmi."""
    predictions = pd.read_csv(HOLDOUT_PREDICTIONS_PATH, encoding="utf-8-sig", keep_default_na=False,
                              dtype={"reviewId": str, "processed_text": str})
    holdout = read_auto(STAGE5_HOLDOUT, keep_default_na=False)
    expected_rows = identity["holdout_rows"]
    if len(predictions) != expected_rows or len(holdout) != expected_rows:
        raise ValueError(
            f"Jumlah holdout pada lock={expected_rows}, Stage 5={len(holdout)}, prediksi={len(predictions)}."
        )
    for key in ("dataset_index", "reviewId"):
        if predictions[key].astype(str).tolist() != holdout[key].astype(str).tolist():
            raise ValueError(f"Kolom {key} pada prediksi berbeda dari holdout Stage 5.")
    if predictions["actual_sentiment"].str.casefold().tolist() != holdout[LABEL_COLUMN].str.casefold().tolist():
        raise ValueError("Label aktual prediksi berbeda dari holdout Stage 5.")
    if TEXT_COLUMN in predictions and predictions[TEXT_COLUMN].tolist() != holdout[TEXT_COLUMN].tolist():
        raise ValueError("Teks prediksi tersimpan berbeda dari holdout Stage 5.")
    predictions[TEXT_COLUMN] = holdout[TEXT_COLUMN].to_numpy()
    return predictions


def final_model_visualization(holdout, evaluation, learning_curve, final_c):
    from sklearn.metrics import classification_report, confusion_matrix

    y_holdout = holdout["actual_sentiment"].str.strip().str.lower().to_numpy()
    predictions = holdout["predicted_sentiment"].str.strip().str.lower().to_numpy()
    if not set(predictions).issubset(LABEL_ORDER):
        raise ValueError("Prediksi holdout mengandung label yang tidak dikenal.")
    print(f"[INFO] Holdout canonical: {len(holdout):,} baris ({HOLDOUT_PREDICTIONS_PATH.name})")

    # --------------------------------------------------------
    # 13. CONFUSION MATRIX
    # --------------------------------------------------------

    if CONFUSION_MATRIX_PATH.exists():

        cm_frame = pd.read_csv(
            CONFUSION_MATRIX_PATH,
            index_col=0,
            encoding="utf-8-sig",
        )

        cm = cm_frame.to_numpy()

    else:

        cm = confusion_matrix(
            y_holdout,
            predictions,
            labels=LABEL_ORDER,
        )

    expected_cm = confusion_matrix(
        y_holdout,
        predictions,
        labels=LABEL_ORDER,
    )
    if (evaluation["confusion_matrix_labels"] != LABEL_ORDER
            or not np.array_equal(cm, expected_cm)
            or not np.array_equal(evaluation["confusion_matrix"], expected_cm)):
        raise ValueError(
            "Confusion matrix artifact tidak cocok dengan final_holdout_predictions.csv."
        )

    plt.figure(figsize=(7, 6))

    plt.imshow(
        cm,
        interpolation="nearest",
    )

    plt.title(
        "Confusion Matrix Holdout Final"
    )

    plt.colorbar()

    plt.xticks(
        range(3),
        LABEL_ORDER,
    )

    plt.yticks(
        range(3),
        LABEL_ORDER,
    )

    plt.xlabel("Prediksi")
    plt.ylabel("Aktual")

    for row in range(3):

        for column in range(3):

            plt.text(
                column,
                row,
                str(cm[row, column]),
                ha="center",
                va="center",
            )

    save_plot(
        "13_confusion_matrix.png"
    )

    # --------------------------------------------------------
    # 14. CLASSIFICATION REPORT
    # --------------------------------------------------------

    report = classification_report(
        y_holdout,
        predictions,
        labels=LABEL_ORDER,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(
        {
            label: report[label]
            for label in LABEL_ORDER
        }
    ).T[
        [
            "precision",
            "recall",
            "f1-score",
        ]
    ]

    x = np.arange(3)
    width = 0.25

    plt.figure(figsize=(10, 5))

    plt.bar(
        x - width,
        report_df["precision"],
        width,
        label="Precision",
    )

    plt.bar(
        x,
        report_df["recall"],
        width,
        label="Recall",
    )

    plt.bar(
        x + width,
        report_df["f1-score"],
        width,
        label="F1",
    )

    plt.xticks(
        x,
        LABEL_ORDER,
    )

    plt.ylim(
        0,
        1.05,
    )

    plt.xlabel("Kelas")
    plt.ylabel("Skor")
    plt.title(
        "Classification Report Holdout Final"
    )

    plt.legend()

    save_plot(
        "14_classification_report.png"
    )

    # --------------------------------------------------------
    # 15. PRECISION RECALL F1
    # --------------------------------------------------------

    plt.figure(figsize=(10, 5))

    plt.bar(
        x - width,
        report_df["precision"],
        width,
        label="Precision",
    )

    plt.bar(
        x,
        report_df["recall"],
        width,
        label="Recall",
    )

    plt.bar(
        x + width,
        report_df["f1-score"],
        width,
        label="F1",
    )

    plt.xticks(
        x,
        LABEL_ORDER,
    )

    plt.ylim(
        0,
        1.05,
    )

    plt.xlabel("Kelas")
    plt.ylabel("Skor")
    plt.title(
        "Precision, Recall, dan F1 per Kelas"
    )

    plt.legend()

    save_plot(
        "15_precision_recall_f1.png"
    )

    # --------------------------------------------------------
    # 16. TRAIN VS CV
    # --------------------------------------------------------

    full_training = learning_curve["results"][-1]
    train_f1 = full_training["train_f1_macro"]
    cv_f1 = full_training["cv_f1_mean"]

    plt.figure(figsize=(7, 5))

    plt.bar(
        ["Train", "CV"],
        [train_f1, cv_f1],
    )

    plt.ylim(
        0,
        1.05,
    )

    plt.ylabel("Macro F1")
    plt.title(
        "Train Macro F1 vs CV Macro F1 pada C={}".format(final_c)
    )

    save_plot(
        "16_train_vs_cv.png"
    )

    # --------------------------------------------------------
    # 17. HOLDOUT PERFORMANCE
    # --------------------------------------------------------

    accuracy = (
        predictions == y_holdout
    ).mean()

    macro_f1 = report["macro avg"]["f1-score"]
    saved_metrics = evaluation["holdout_metrics"]
    if not np.isclose(accuracy, saved_metrics["accuracy"]) or not np.isclose(macro_f1, saved_metrics["f1_macro"]):
        raise ValueError("Metrik evaluasi final berbeda dari prediksi holdout tersimpan.")

    visualization_metrics = {
        "accuracy": saved_metrics["accuracy"],
        "precision_macro": saved_metrics["precision_macro"],
        "recall_macro": saved_metrics["recall_macro"],
        "macro_f1": saved_metrics["f1_macro"],
        "weighted_f1": saved_metrics["f1_weighted"],
        "error_rate": saved_metrics.get("error_rate", 1.0 - saved_metrics["accuracy"]),
        "classification_report": {
            label.capitalize() if label in LABEL_ORDER else label: scores
            for label, scores in report.items()
        },
        "n_holdout": len(holdout),
        "random_state": evaluation["split"]["random_state"],
        "model_version": evaluation["model_version"],
    }
    (OUTPUT_DIR / "visualization_metrics.json").write_text(
        json.dumps(visualization_metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    plt.figure(figsize=(7, 5))

    plt.bar(
        [
            "Accuracy",
            "Macro F1",
        ],
        [
            accuracy,
            macro_f1,
        ],
    )

    plt.ylim(
        0,
        1.05,
    )

    plt.ylabel("Skor")
    plt.title(f"Kinerja Holdout Final (n={len(y_holdout):,})")

    save_plot(
        "17_holdout_performance.png"
    )


# ============================================================
# 18. ROC-AUC MULTICLASS HOLDOUT
# ============================================================

def plot_roc_auc(holdout, pipeline):
    """Hitung ROC-AUC dari decision function model dan holdout Stage 5 yang sudah diverifikasi."""
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize

    y_expected = holdout["actual_sentiment"].str.strip().str.lower().to_numpy()
    texts = holdout[TEXT_COLUMN]
    scores = pipeline.decision_function(texts)
    classes = [str(c).strip().lower() for c in pipeline.classes_]

    if scores.ndim != 2 or scores.shape[1] != len(classes):
        raise ValueError(
            f"Shape decision_function tidak sesuai: {scores.shape}; classes={classes}"
        )

    y_bin = label_binarize(y_expected, classes=classes)

    plt.figure(figsize=(9, 7))
    auc_values = {}

    for i, label in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], scores[:, i])
        roc_auc = auc(fpr, tpr)
        auc_values[label] = float(roc_auc)

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{label.capitalize()} (AUC={roc_auc:.3f})",
        )

    plt.plot(
        [0, 1],
        [0, 1],
        "r--",
        linewidth=1.5,
        label="Random",
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Multiclass Holdout Final (Decision Function)")
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)

    # Tambahkan ringkasan nilai AUC di dalam area grafik. Nilai AUC
    # tetap dipertahankan di legenda, sehingga pembaca dapat melihat
    # angka baik dari legenda maupun kotak ringkasan.
    auc_text = "Nilai AUC\n" + "\n".join(
        f"{label.capitalize()}: {auc_values[label]:.3f}"
        for label in classes
    )
    plt.gca().text(
        0.03,
        0.97,
        auc_text,
        transform=plt.gca().transAxes,
        ha="left",
        va="top",
        fontsize=9,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor="gray",
            alpha=0.9,
        ),
    )

    plt.legend(loc="lower right")
    plt.grid(alpha=0.2)
    save_plot("18_roc_auc.png")


# ============================================================
# 19-23 TEXT ANALYSIS
# ============================================================

def text_analysis(df):

    text = (
        df["processed_text"]
        .fillna("")
        .astype(str)
    )

    labels = (
        df["sentiment_label_final"]
        .astype(str)
        .str.lower()
    )

    # --------------------------------------------------------
    # 18-20 WORDCLOUD
    # --------------------------------------------------------

    try:

        from wordcloud import WordCloud

        for label, number in [
            ("positif", 19),
            ("netral", 20),
            ("negatif", 21),
        ]:

            joined = " ".join(
                text[
                    labels == label
                ].tolist()
            )

            if not joined.strip():
                continue

            wordcloud = WordCloud(
                width=1600,
                height=900,
                background_color="white",
                collocations=False,
            ).generate(joined)

            plt.figure(
                figsize=(12, 7)
            )

            plt.imshow(
                wordcloud,
                interpolation="bilinear",
            )

            plt.axis("off")

            plt.title(
                f"WordCloud Sentimen {label.capitalize()}"
            )

            save_plot(
                f"{number:02d}_wordcloud_{label}.png"
            )

    except ImportError:

        warnings.warn(
            "Package wordcloud belum tersedia.\n"
            "Install dengan:\n"
            "pip install wordcloud"
        )

    # --------------------------------------------------------
    # 21. WORD FREQUENCY
    # --------------------------------------------------------

    counter = Counter()

    for sentence in text:

        tokens = re.findall(
            r"\b[\w_]+\b",
            sentence.lower(),
        )

        counter.update(
            token
            for token in tokens
            if len(token) > 1
        )

    top_words = counter.most_common(20)

    if top_words:

        frequency_df = pd.DataFrame(
            top_words,
            columns=[
                "word",
                "count",
            ],
        ).sort_values(
            "count"
        )

        plt.figure(figsize=(10, 7))

        plt.barh(
            frequency_df["word"],
            frequency_df["count"],
        )

        plt.xlabel("Frekuensi")
        plt.ylabel("Kata")
        plt.title(
            "20 Kata Paling Sering Muncul"
        )

        save_plot(
            "22_word_frequency.png"
        )

    # --------------------------------------------------------
    # 22. BIGRAM
    # --------------------------------------------------------

    bigram_counter = Counter()

    for sentence in text:

        tokens = re.findall(
            r"\b[\w_]+\b",
            sentence.lower(),
        )

        bigram_counter.update(
            zip(
                tokens,
                tokens[1:],
            )
        )

    bigrams = [
        (
            f"{first} {second}",
            count,
        )
        for (
            first,
            second,
        ), count in bigram_counter.most_common(15)
    ]

    if bigrams:

        bigram_df = pd.DataFrame(
            bigrams,
            columns=[
                "bigram",
                "count",
            ],
        ).sort_values(
            "count"
        )

        plt.figure(figsize=(10, 7))

        plt.barh(
            bigram_df["bigram"],
            bigram_df["count"],
        )

        plt.xlabel("Frekuensi")
        plt.ylabel("Bigram")
        plt.title(
            "15 Bigram Paling Sering Muncul"
        )

        save_plot(
            "23_ngram.png"
        )

def load_aspect_data(identity: dict) -> pd.DataFrame:
    manifest = load_json(STAGE4.with_suffix(".manifest.json"))
    if manifest["dataset_sha256"] != identity["dataset_sha256"] or manifest["aspects_sha256"] != sha256(STAGE4):
        raise ValueError("Identitas aspek berbeda dari dataset aktif. Jalankan pipeline mulai Stage 4.")
    return read_auto(STAGE4, keep_default_na=False)


def aspect_analysis(aspect_df):
    aspect_column = "aspect"
    sentiment_column = "aspect_sentiment_label"
    if aspect_df.empty:
        warnings.warn("Stage 4 tidak memiliki data aspek.")
        return

    # --------------------------------------------------------
    # 23. ASPECT DISTRIBUTION
    # --------------------------------------------------------

    aspect_counts = (
        aspect_df[
            aspect_column
        ]
        .astype(str)
        .value_counts()
        .head(20)
        .sort_values()
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        aspect_counts.index,
        aspect_counts.values,
    )

    plt.xlabel("Jumlah data")
    plt.ylabel("Aspek")
    plt.title(
        "Distribusi Aspek"
    )

    save_plot(
        "24_aspect_distribution.png"
    )

    # --------------------------------------------------------
    # 24. ASPECT × SENTIMENT
    # --------------------------------------------------------

    pivot = pd.crosstab(
        aspect_df[
            aspect_column
        ].astype(str),
        aspect_df[
            sentiment_column
        ].astype(str).str.lower(),
    )

    for label in LABEL_ORDER:

        if label not in pivot.columns:
            pivot[label] = 0

    pivot = pivot[
        LABEL_ORDER
    ]

    top_aspects = (
        pivot.sum(axis=1)
        .sort_values(
            ascending=False
        )
        .head(15)
        .index
    )

    pivot = pivot.loc[
        top_aspects
    ]

    plt.figure(figsize=(11, 7))

    bottom = np.zeros(
        len(pivot)
    )

    for label in LABEL_ORDER:

        values = pivot[
            label
        ].values

        plt.bar(
            pivot.index,
            values,
            bottom=bottom,
            label=label,
        )

        bottom += values

    plt.xticks(
        rotation=35,
        ha="right",
    )

    plt.xlabel("Aspek")
    plt.ylabel("Jumlah")
    plt.title(
        "Aspek berdasarkan Sentimen"
    )

    plt.legend()

    save_plot(
        "25_aspect_sentiment.png"
    )

def plot_learning_curve(learning_curve):
    """Plot hasil eksperimen learning curve terkunci yang sudah tersimpan."""
    rows = learning_curve["results"]
    train_sizes = [row["train_fraction_of_fold"] for row in rows]
    train_sizes_absolute = [row["train_samples"] for row in rows]
    train_scores = [row["train_f1_macro"] for row in rows]
    cv_scores = [row["cv_f1_mean"] for row in rows]

    plt.figure(figsize=(10, 6))

    plt.plot(
        train_sizes_absolute,
        train_scores,
        marker="o",
        linewidth=2,
        label="Training Macro F1"
    )

    plt.plot(
        train_sizes_absolute,
        cv_scores,
        marker="o",
        linewidth=2,
        label="Cross-Validation Macro F1"
    )

    plt.xlabel(
        "Rata-rata jumlah ulasan latih per fold"
    )

    plt.ylabel(
        "Macro F1"
    )

    plt.title(
        "Learning Curve Model SVM"
    )

    plt.legend()

    plt.grid(
        True,
        alpha=0.3
    )

    output_path = OUTPUT_DIR / "26_learning_curve_svm.png"
    save_plot("26_learning_curve_svm.png")

    print(
        f"[PASS] Learning curve: {output_path}"
    )

    # ------------------------------------------------------------------
    # Save numerical results
    # ------------------------------------------------------------------
    result_df = pd.DataFrame({
        "training_size": train_sizes_absolute,
        "training_fraction": train_sizes,
        "training_macro_f1": train_scores,
        "cv_macro_f1": cv_scores
    })

    result_path = (
        OUTPUT_DIR /
        "26_learning_curve_svm.csv"
    )

    result_df.to_csv(
        result_path,
        index=False
    )

    print(
        f"[PASS] Learning curve data: {result_path}"
    )

# ============================================================
# MAIN
# ============================================================

def main():
    global OUTPUT_DIR

    lock = verify_best_config_agrees()
    df, _, identity, dataset_path = load_development_cohort(split_dir=STAGE5_HOLDOUT.parent)
    if lock.get("input_identity") != identity:
        raise ValueError("Konfigurasi terkunci tidak cocok dengan identitas Stage 5.")
    experiment_data = load_locked_experiments(lock, identity)
    final_c = lock["model"]["svm"]["C"]
    training_identity = {
        **{key: identity[key] for key in ("dataset_sha256", "development_sha256", "holdout_sha256")},
        "config_sha256": model_configuration_sha256(),
    }
    evaluation = load_json(FINAL_EVALUATION_JSON_PATH)
    if not matches_training_identity(evaluation, training_identity, "configuration"):
        raise ValueError("Evaluasi model final berbeda dari lock dan split aktif.")
    model, _ = load_fitted_pipeline(MODEL_PATH, training_identity, df["preprocessing_version"].iloc[0])
    holdout = load_holdout_predictions(identity)
    aspects = load_aspect_data(identity)
    learning_curve = load_json(LEARNING_CURVE_PATH)
    if (learning_curve.get("input_identity") != identity
            or learning_curve["configuration_source"]["model_configuration_sha256"] != training_identity["config_sha256"]):
        raise ValueError("Learning curve berasal dari konfigurasi lain. Jalankan python -m scripts.learning_curve_analysis.")

    destination = OUTPUT_DIR
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f_visualizations")
    run_dir = destination.parent / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    print("=" * 80)
    print("VISUALISASI HASIL PENELITIAN - WAYGROUND")
    print("=" * 80)
    print(f"Dataset: {len(df):,} ulasan | Holdout Stage 5: {len(holdout):,}")
    experiment_manifest = lock["experiment_verification"]["run_manifest"]
    print(f"Run eksperimen: {experiment_manifest}")

    OUTPUT_DIR = run_dir
    try:
        print("\n[1/7] Dataset visualization")
        plot_dataset(df)
        print("\n[2/7] Experiment visualization")
        plot_experiments(experiment_data, final_c)
        print("\n[3/7] Final model visualization")
        final_model_visualization(holdout, evaluation, learning_curve, final_c)
        print("\n[4/7] ROC-AUC visualization")
        plot_roc_auc(holdout, model)
        print("\n[5/7] Text analysis visualization")
        text_analysis(df)
        print("\n[6/7] Aspect visualization")
        aspect_analysis(aspects)
        print("\n[7/7] Learning curve visualization")
        plot_learning_curve(learning_curve)
    finally:
        OUTPUT_DIR = destination

    generated = sorted(path.name for path in run_dir.glob("*.png"))
    missing = sorted(CHART_EXPLANATIONS.keys() - set(generated))
    summary = {
        "status": "PARTIAL" if missing else "PASS",
        "dataset": str(dataset_path.relative_to(PROJECT_ROOT)),
        "dataset_rows": len(df),
        "model": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "model_version": evaluation["model_version"],
        "training_identity": training_identity,
        "experiment_run_manifest": experiment_manifest,
        "holdout_predictions": str(HOLDOUT_PREDICTIONS_PATH.relative_to(PROJECT_ROOT)),
        "expected_holdout_rows": identity["holdout_rows"],
        "observed_holdout_rows": len(holdout),
        "final_metrics": evaluation["metrics"],
        "final_config_C": final_c,
        "generated_png_count": len(generated),
        "generated_files": generated,
        "missing_files": missing,
        "final_model_retraining_performed": False,
        "diagnostic_training_performed": False,
        "holdout_used_for_learning_curve": False,
        "dataset_modified": False,
        "model_modified": False,
    }
    (run_dir / "visualization_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    destination.mkdir(parents=True, exist_ok=True)
    for path in run_dir.iterdir():
        copy2(path, destination / path.name)
    print(f"\n[{summary['status']}] Grafik dibuat: {len(generated)} | Output: {destination}")
    print(f"Arsip run: {run_dir}")


if __name__ == "__main__":
    main()
