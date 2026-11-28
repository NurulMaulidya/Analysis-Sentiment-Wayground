from __future__ import annotations

import json
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

import csv
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.sparse as sp

from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

# ============================================================
# CONFIGURATION
# ============================================================
# Root project, dataset canonical, dan artefak model diambil dari
# shared/final_config.py supaya visualisasi ini tidak pernah mengarah ke
# path berbeda dari yang dipakai pipeline dan training.

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.run_pipeline import stage5_split
from scripts.evaluate_oof_generalization import development_folds
from scripts.experiments.common import load_development_cohort

from scripts.final_config import (  # noqa: E402
    DATASET_RELATIVE_PATH,
    FINAL_PIPELINE_PATH,
    FINAL_PREDICTIONS_PATH,
    FINAL_CLASSIFICATION_REPORT_PATH,
    FINAL_CONFUSION_MATRIX_PATH,
    FINAL_EVALUATION_PATH,
    FINAL_MODEL_CONFIG,
    LABEL_COLUMN,
    RANDOM_STATE,
    TEXT_COLUMN,
)

# Konfigurasi model final terkunci (dipakai learning curve, dll).
_SVM_CFG = FINAL_MODEL_CONFIG["svm"]

# Alias kompatibilitas untuk kode visualisasi lama
ROOT = PROJECT_ROOT

DATASET_PATH = PROJECT_ROOT / DATASET_RELATIVE_PATH

MODEL_PATH = Path(FINAL_PIPELINE_PATH)

EXPERIMENTS_DIR = (
    PROJECT_ROOT
    / "output"
    / "experiments"
)

# Artefak hasil akhir (dipakai untuk visualisasi model final).
HOLDOUT_PREDICTIONS_PATH = Path(FINAL_PREDICTIONS_PATH)
CLASSIFICATION_REPORT_PATH = Path(FINAL_CLASSIFICATION_REPORT_PATH)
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

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# LOCKED EXPERIMENT RESULTS
# These are existing experiment results.
# This script does NOT retrain anything.
#
# Data diambil dari file JSON hasil eksperimen yang tersimpan di
# output/experiments/. Tidak ada angka eksperimen yang ditulis manual di
# sini, sehingga grafik selalu konsisten dengan hasil eksperimen terbaru.
# ============================================================

def load_experiment_json(filename: str):
    """Baca satu file JSON hasil eksperimen. None bila file tidak ada."""
    path = EXPERIMENTS_DIR / filename
    if not path.exists():
        warnings.warn(
            f"File hasil eksperimen tidak ditemukan: {path}. "
            "Grafik yang bergantung pada file ini dilewati."
        )
        return None
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def load_split_results() -> list[dict]:
    """Eksperimen 1 - sensitivitas ukuran data latih pada development."""
    data = load_experiment_json("experiment_1_split_results.json")
    if not data:
        return []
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


def load_threshold_results() -> list[dict]:
    """Eksperimen 2 - distribusi label development per threshold lexicon."""
    data = load_experiment_json("experiment_2_threshold.json")
    if not data:
        return []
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


def load_tfidf_results() -> list[tuple]:
    """Experiment 3 - konfigurasi TF-IDF (max_features, n-gram, sublinear)."""
    data = load_experiment_json("experiment_3_tfidf_results_v4.json")
    if not data:
        return []
    rows = []
    for row in data.get("results", []):
        ngram = row.get("ngram_range", [1, 1])
        if isinstance(ngram, str):
            ngram = json.loads(ngram.replace("'", '"'))
        ngram_label = (
            f"{int(ngram[0])}-{int(ngram[-1])} gram"
            if len(ngram) > 1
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


def load_imbalance_results() -> list[tuple]:
    """Experiment 5 - penanganan class imbalance."""
    data = load_experiment_json("experiment_5_class_imbalance_results.json")
    if not data:
        return []
    return [
        (str(row["method"]), float(row["cv_macro_f1_mean"]))
        for row in data.get("results", [])
    ]


def load_ovo_ovr_results() -> list[tuple]:
    """Experiment 6 - One-vs-One vs One-vs-Rest."""
    data = load_experiment_json("experiment_6_ovo_ovr_results.json")
    if not data:
        return []
    rows = []
    for row in data.get("strategies", []):
        strategy = str(row.get("strategy", "")).upper()
        f1 = row.get("cv_f1_macro_mean", row.get("mean_f1_macro"))
        if f1 is None:
            continue
        rows.append((strategy, float(f1)))
    return rows


def load_regularization_results() -> list[tuple]:
    """Experiment 7 - sensitivitas regularisasi terhadap C."""
    data = load_experiment_json("experiment_7_regularization_results.json")
    if not data:
        return []
    rows = []
    for row in data.get("results", []):
        rows.append(
            (
                float(row["C"]),
                float(row["train_macro_f1_mean"]),
                float(row["cv_macro_f1_mean"]),
                float(row.get("train_cv_macro_f1_gap", 0.0)),
            )
        )
    return rows


def load_svm_kernel_results() -> list[tuple]:
    """Experiment 4 - perbandingan kernel SVM."""
    data = load_experiment_json("experiment_4_svm_results_v3.json")
    if not data:
        return []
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
    "02_distribusi_sentimen.png": "Menunjukkan distribusi 3 kelas sentimen pada dataset canonical sebanyak 3.060 ulasan.",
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
    "16_train_vs_cv.png": "Membandingkan Macro F1 training dan cross-validation pada nilai C final yang benar-benar dikunci.",
    "17_holdout_performance.png": "Menampilkan Accuracy dan Macro F1 model final pada 612 data holdout yang tidak digunakan untuk pemilihan model.",
    "18_roc_auc.png": "Menunjukkan kemampuan diskriminasi model final pada holdout menggunakan decision function SVM; AUC mendekati 1 menunjukkan pemisahan kelas yang lebih baik.",
    "19_wordcloud_positif.png": "Menampilkan kata yang paling dominan pada ulasan berlabel positif; ukuran kata menunjukkan frekuensi relatif.",
    "20_wordcloud_netral.png": "Menampilkan kata yang paling dominan pada ulasan berlabel netral; ukuran kata menunjukkan frekuensi relatif.",
    "21_wordcloud_negatif.png": "Menampilkan kata yang paling dominan pada ulasan berlabel negatif; ukuran kata menunjukkan frekuensi relatif.",
    "22_word_frequency.png": "Menampilkan 20 kata yang paling sering muncul pada seluruh ulasan setelah preprocessing.",
    "23_ngram.png": "Menampilkan 15 bigram yang paling sering muncul untuk melihat pasangan kata yang dominan.",
    "24_aspect_distribution.png": "Menunjukkan jumlah ulasan yang teridentifikasi pada setiap aspek pembelajaran yang dianalisis.",
    "25_aspect_sentiment.png": "Menunjukkan komposisi sentimen positif, netral, dan negatif pada aspek-aspek utama.",
    "26_learning_curve_svm.png": "Menunjukkan perubahan Macro F1 training dan cross-validation ketika jumlah data development ditambah; grafik ini bersifat diagnostik dan tidak menggunakan holdout.",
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


def normalize_column(column):
    return (
        str(column)
        .strip()
        .lower()
        .replace("_", " ")
        .replace("-", " ")
    )


def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            "Dataset canonical tidak ditemukan:\n"
            f"{DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    required_columns = [
        "processed_text",
        "sentiment_label_final",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Kolom wajib dataset tidak ditemukan: "
            + ", ".join(missing)
        )

    print(
        f"[PASS] Dataset canonical loaded: "
        f"{len(df)} rows"
    )

    print(
        f"[INFO] Dataset path: {DATASET_PATH}"
    )

    return df

def find_json(keywords):
    """
    Mencari file JSON hasil eksperimen hanya pada
    output/experiments canonical.

    Tidak melakukan training atau eksperimen ulang.
    """

    if not EXPERIMENTS_DIR.exists():
        return None

    candidates = []

    for path in EXPERIMENTS_DIR.rglob("*.json"):
        name = path.name.lower()

        if all(
            keyword.lower() in name
            for keyword in keywords
        ):
            candidates.append(path)

    if not candidates:
        return None

    # Gunakan file paling baru hanya jika memang ada
    # beberapa file historis dengan pola nama yang sama.
    return max(
        candidates,
        key=lambda p: p.stat().st_mtime,
    )

def load_json(path):

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def flatten_records(obj):

    records = []

    if isinstance(obj, list):

        for item in obj:

            if isinstance(item, dict):
                records.append(item)

    elif isinstance(obj, dict):

        possible_keys = [
            "results",
            "experiments",
            "records",
            "data",
            "runs",
            "actual_results",
        ]

        for key in possible_keys:

            value = obj.get(key)

            if isinstance(value, list):

                records.extend(
                    item
                    for item in value
                    if isinstance(item, dict)
                )

    return records


# ============================================================
# 01-03 DATASET
# ============================================================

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

def plot_experiments():

    # --------------------------------------------------------
    # 04. SPLIT
    # --------------------------------------------------------

    split_df = pd.DataFrame(
        load_split_results()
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
        load_threshold_results()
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
        load_tfidf_results(),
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
    kernel_rows = load_svm_kernel_results()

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
        load_regularization_results(),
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
    final_c = 1.5
    final_rows = regularization_df[
        np.isclose(
            pd.to_numeric(regularization_df["C"], errors="coerce"),
            final_c,
        )
    ]
    if not final_rows.empty:
        final_y = float(final_rows.iloc[0]["cv_f1"])
        ax.annotate(
            "Final C=1.5",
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
        load_imbalance_results(),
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
        load_ovo_ovr_results(),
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

def final_model_visualization(df):

    try:

        import joblib

        from sklearn.metrics import (
            classification_report,
            confusion_matrix,
        )


    except ImportError as error:

        raise RuntimeError(
            f"Dependensi sklearn/joblib tidak tersedia: {error}"
        )

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model final tidak ditemukan:\n{MODEL_PATH}"
        )

    # --------------------------------------------------------
    # SUMBER DATA: artefak hasil akhir, bukan split ulang.
    #
    # Visualisasi ini harus menampilkan hasil model final yang BENAR-BENAR
    # dipakai website. Karena itu confusion matrix, classification report,
    # dan metrik diambil dari output/experiments/final_* yang ditulis oleh
    # scripts/train_final_model.py pada run training yang sama.
    # --------------------------------------------------------

    if not HOLDOUT_PREDICTIONS_PATH.exists():

        raise FileNotFoundError(
            "Artefak prediksi holdout final tidak ditemukan:\n"
            f"{HOLDOUT_PREDICTIONS_PATH}\n"
            "Jalankan: python scripts/train_final_model.py"
        )

    holdout = pd.read_csv(
        HOLDOUT_PREDICTIONS_PATH,
        encoding="utf-8-sig",
    )

    y_holdout = (
        holdout["actual_sentiment"]
        .astype(str)
        .str.strip()
        .str.lower()
        .to_numpy()
    )

    predictions = (
        holdout["predicted_sentiment"]
        .astype(str)
        .str.strip()
        .str.lower()
        .to_numpy()
    )

    print(
        f"[INFO] Holdout canonical: {len(y_holdout)} baris "
        f"({HOLDOUT_PREDICTIONS_PATH.name})"
    )

    if len(y_holdout) != 612:
        raise ValueError(
            f"Holdout final harus 612 baris, tetapi ditemukan {len(y_holdout)}."
        )

    if len(y_holdout) != len(predictions):
        raise ValueError("Jumlah actual dan predicted holdout tidak sama.")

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
    if not np.array_equal(np.asarray(cm), expected_cm):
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

    regularization_rows = load_regularization_results()
    if not regularization_rows:
        warnings.warn('Data eksperimen regularisasi tidak tersedia. Grafik 16 dilewati.')
        return
    final_c = float(_SVM_CFG["C"])
    matching_final = [
        row for row in regularization_rows
        if abs(float(row[0]) - final_c) < 1e-12
    ]
    if not matching_final:
        raise ValueError(
            f"Experiment 7 tidak memiliki hasil untuk C={final_c}. "
            "Grafik Train vs CV tidak boleh mengambil baris terakhir secara otomatis."
        )
    selected_row = matching_final[0]
    train_f1 = selected_row[1]
    cv_f1 = selected_row[2]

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

    macro_f1 = report[
        "macro avg"
    ][
        "f1-score"
    ]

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
    plt.title(
        "Kinerja Holdout Final"
    )

    save_plot(
        "17_holdout_performance.png"
    )


# ============================================================
# 18. ROC-AUC MULTICLASS HOLDOUT
# ============================================================

def plot_roc_auc():
    """ROC-AUC multiclass holdout menggunakan decision_function SVM.

    Jika teks tidak tersimpan pada final_holdout_predictions.csv, holdout
    direkonstruksi secara deterministik dari dataset canonical dengan split
    80:20, random_state=42, dan stratifikasi yang sama seperti training final.
    """
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize

    if not HOLDOUT_PREDICTIONS_PATH.exists() or not MODEL_PATH.exists():
        warnings.warn("Artefak model/holdout tidak lengkap. ROC-AUC dilewati.")
        return

    holdout_pred = pd.read_csv(
        HOLDOUT_PREDICTIONS_PATH,
        encoding="utf-8-sig",
    )
    required_pred = {"actual_sentiment", "predicted_sentiment"}
    if not required_pred.issubset(holdout_pred.columns):
        warnings.warn(
            "Kolom actual_sentiment/predicted_sentiment tidak lengkap. ROC-AUC dilewati."
        )
        return

    y_expected = (
        holdout_pred["actual_sentiment"]
        .astype(str).str.strip().str.lower()
        .to_numpy()
    )

    if "processed_text" in holdout_pred.columns:
        texts = holdout_pred["processed_text"].fillna("").astype(str)
    else:
        _, holdout = stage5_split(False)
        labels = holdout[LABEL_COLUMN].astype(str).str.strip().str.lower().to_numpy()
        if not np.array_equal(labels, y_expected):
            raise ValueError("Label dan urutan holdout Stage 5 berbeda dari hasil evaluasi tersimpan.")
        if "reviewId" in holdout_pred and not holdout["reviewId"].equals(holdout_pred["reviewId"]):
            raise ValueError("Identitas ulasan holdout Stage 5 berbeda dari hasil evaluasi tersimpan.")
        texts = holdout[TEXT_COLUMN].astype(str)

    pipeline = joblib.load(MODEL_PATH)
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

def read_tabular_auto(file_path):
    """
    Membaca file CSV/TSV dengan deteksi delimiter otomatis.
    Tidak mengubah isi file sumber.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {file_path}")

    # Baca sample untuk mendeteksi delimiter
    with open(file_path, "r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(10000)

    try:
        dialect = csv.Sniffer().sniff(
            sample,
            delimiters=",;\t|"
        )
        delimiter = dialect.delimiter
    except csv.Error:
        # Fallback umum untuk file project ini
        delimiter = ";"

    print(
        f"[INFO] Membaca file aspek: {file_path.name} "
        f"(delimiter={repr(delimiter)})"
    )

    df = pd.read_csv(
        file_path,
        sep=delimiter,
        encoding="utf-8-sig"
    )

    print(
        f"[PASS] File aspek loaded: "
        f"{len(df)} rows x {len(df.columns)} columns"
    )

    return df

# ============================================================
# 23-24 ASPECT ANALYSIS
# ============================================================

def aspect_analysis():

    candidates = []

    search_dirs = [
        ROOT / "data" / "pipeline_output",
        ROOT / "output",
    ]

    for base in search_dirs:

        if not base.exists():
            continue

        for path in base.rglob("*.csv"):

            try:

                columns = pd.read_csv(
                    path,
                    nrows=0,
                ).columns

            except Exception:

                continue

            normalized = [
                normalize_column(c)
                for c in columns
            ]

            has_aspect = any(
                "aspect" in c
                for c in normalized
            )

            has_sentiment = any(
                (
                    "sentiment" in c
                    or "label" in c
                )
                for c in normalized
            )

            if has_aspect and has_sentiment:

                candidates.append(path)

    if not candidates:

        warnings.warn(
            "Dataset aspek tidak ditemukan. "
            "Grafik 23-24 tidak dibuat."
        )

        return

    preferred_aspect_path = ROOT / "data" / "pipeline_output" / "stage4_aspects.csv"
    if preferred_aspect_path.exists():
        aspect_path = preferred_aspect_path
    else:
        raise FileNotFoundError(
            "Sumber aspek final tidak ditemukan: "
            f"{preferred_aspect_path}. "
            "Visualisasi tidak boleh memilih CSV aspek berdasarkan waktu modifikasi."
        )

    aspect_df = read_tabular_auto(aspect_path)

    print("[INFO] Kolom aspect:")
    for col in aspect_df.columns:
        print(f"       - {col}")

    if aspect_df.empty:
        warnings.warn(
            "File aspek berhasil dibaca tetapi tidak memiliki data. "
            "Visualisasi aspek dilewati."
        )
        return

    aspect_column = next(
        (
            c
            for c in aspect_df.columns
            if "aspect" in normalize_column(c)
        ),
        None,
    )

    sentiment_column = next(
        (
            c
            for c in aspect_df.columns
            if (
                "sentiment"
                in normalize_column(c)
                or "label"
                in normalize_column(c)
            )
        ),
        None,
    )

    if (
        aspect_column is None
        or sentiment_column is None
    ):

        warnings.warn(
            f"Kolom aspek/sentimen tidak ditemukan "
            f"pada {aspect_path}"
        )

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

def plot_learning_curve():
    """
    Membuat learning curve menggunakan development set saja.

    Holdout set TIDAK digunakan.
    Tidak mengubah dataset atau model final.
    Tidak melakukan training ulang final model.
    Training yang dilakukan hanya untuk menghasilkan
    titik diagnostik learning curve.
    """

    print("[INFO] Membuat learning curve...")

    dataset, dev_ids, identity, _ = load_development_cohort()
    development = dataset.iloc[dev_ids]
    X_dev, y_dev = development[TEXT_COLUMN], development[LABEL_COLUMN]
    pipeline = joblib.load(MODEL_PATH)
    if getattr(pipeline, "wayground_dataset_sha256_", identity["dataset_sha256"]) != identity["dataset_sha256"]:
        raise ValueError("Model learning curve berasal dari versi dataset yang berbeda.")
    print(f"[INFO] Development Stage 5: {len(X_dev)} | holdout disisihkan: {identity['holdout_rows']}")

    train_sizes = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
    train_sizes_absolute, train_scores, cv_scores = [], [], []
    folds = development_folds(y_dev, development)
    for fraction in train_sizes:
        fold_sizes, fold_train_scores, fold_cv_scores = [], [], []
        for train, valid in folds:
            subset_size = max(y_dev.nunique(), int(len(train) * fraction))
            if subset_size < len(train):
                train, _ = train_test_split(train, train_size=subset_size, random_state=RANDOM_STATE,
                                            stratify=y_dev.iloc[train])
            model = clone(pipeline).fit(X_dev.iloc[train], y_dev.iloc[train])
            fold_sizes.append(len(train))
            fold_train_scores.append(f1_score(y_dev.iloc[train], model.predict(X_dev.iloc[train]), average="macro"))
            fold_cv_scores.append(f1_score(y_dev.iloc[valid], model.predict(X_dev.iloc[valid]), average="macro"))
        train_sizes_absolute.append(round(np.mean(fold_sizes)))
        train_scores.append(np.mean(fold_train_scores))
        cv_scores.append(np.mean(fold_cv_scores))
        print(f"[INFO] {fraction:.0%} baris latih per fold | Train F1={train_scores[-1]:.4f} | CV F1={cv_scores[-1]:.4f}")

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
        "Jumlah Data Training"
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

def cleanup_visualization_outputs():
    """Bersihkan grafik visualisasi lama agar output tidak tercampur."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in OUTPUT_DIR.glob("*.png"):
        path.unlink()
    for path in OUTPUT_DIR.glob("*_learning_curve_svm.csv"):
        path.unlink()


def main():
    cleanup_visualization_outputs()

    print("=" * 80)
    print("VISUALISASI HASIL PENELITIAN - WAYGROUND")
    print("=" * 80)

    print()
    print("[INFO] Mode: VISUALISASI SAJA")
    print("[INFO] Final model retraining: TIDAK")
    print("[INFO] Dataset diubah: TIDAK")
    print("[INFO] Model diubah: TIDAK")
    print("[INFO] Sumber metrik model final: output/experiments/final_*")
    print()

    df = load_dataset()

    print()
    print("[1/7] Dataset visualization...")
    plot_dataset(df)

    print()
    print("[2/7] Experiment visualization...")
    plot_experiments()

    print()
    print("[3/7] Final model visualization...")
    final_model_visualization(df)

    print()
    print("[4/7] ROC-AUC visualization...")
    plot_roc_auc()

    print()
    print("[5/7] Text analysis visualization...")
    text_analysis(df)

    print()
    print("[6/7] Aspect visualization...")
    aspect_analysis()

    print()
    print("[7/7] Learning curve visualization...")
    plot_learning_curve()

    generated_files = sorted(
        OUTPUT_DIR.glob("*.png")
    )

    final_metrics = {}
    if FINAL_EVALUATION_JSON_PATH.exists():
        with FINAL_EVALUATION_JSON_PATH.open(
            "r", encoding="utf-8-sig"
        ) as handle:
            final_metrics = json.load(handle).get("metrics", {})

    summary = {
        "status": "PASS",
        "dataset": str(DATASET_PATH.relative_to(PROJECT_ROOT)),
        "dataset_rows": int(len(df)),
        "model": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "holdout_predictions": str(
            HOLDOUT_PREDICTIONS_PATH.relative_to(PROJECT_ROOT)
        ),
        "final_metrics": final_metrics,
        "generated_png_count": len(
            generated_files
        ),
        "expected_holdout_rows": 612,
        "final_config_C": float(_SVM_CFG["C"]),
        "generated_files": [
            file.name
            for file in generated_files
        ],
        "final_model_retraining_performed": False,
        "diagnostic_training_performed": True,
        "holdout_used_for_learning_curve": False,
        "dataset_modified": False,
        "model_modified": False,
    }

    with (
        OUTPUT_DIR
        / "visualization_summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("=" * 80)
    print("VISUALISASI SELESAI")
    print("=" * 80)
    print(
        f"[PASS] Grafik dibuat: "
        f"{len(generated_files)}"
    )
    print(
        f"[INFO] Output: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
