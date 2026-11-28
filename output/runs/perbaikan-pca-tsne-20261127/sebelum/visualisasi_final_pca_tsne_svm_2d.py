"""
VISUALISASI FINAL SVM + PCA + t-SNE
===================================

Tujuan:
1. Menampilkan PCA 2D dengan nilai explained variance.
2. Menampilkan PCA 3D dengan nilai explained variance.
3. Menampilkan t-SNE 2D dengan parameter dan jumlah sampel.
4. Menampilkan PCA vs t-SNE.
5. Menampilkan visualisasi pendukung SVM 2D:
   - kelas positif vs negatif
   - hyperplane
   - margin +1 dan -1
   - support vector
   - persamaan hyperplane
   - ||w||
   - half-margin dan lebar margin
   - accuracy/F1 diagnostik (bukan performa model final)

CATATAN METODOLOGIS:
- Model final penelitian adalah multiclass: negatif, netral, positif.
- Hyperplane SVM 2D di script ini adalah MODEL KHUSUS VISUALISASI.
- SVM 2D hanya menggunakan kelas positif dan negatif.
- Holdout canonical 20% TIDAK digunakan.
- TF-IDF untuk SVM 2D diambil dari final_pipeline.joblib pada development
  sehingga representasi TF-IDF konsisten dengan model final.
- PCA/t-SNE hanya visualisasi eksploratif, bukan metrik evaluasi.
"""

from __future__ import annotations

from pathlib import Path
import json
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC


# ============================================================
# PATH & CONFIG
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.run_pipeline import stage5_split
from shared.final_config import DATASET_RELATIVE_PATH, FINAL_MODEL_CONFIG, FINAL_PIPELINE_PATH, RANDOM_STATE

DATASET = ROOT / DATASET_RELATIVE_PATH
MODEL_PATH = FINAL_PIPELINE_PATH

OUTPUT_DIR = ROOT / "output" / "visualization_test" / "final_explained"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PCA_SAMPLE_SIZE = 1200
TSNE_SAMPLE_SIZE = 600
TSNE_PERPLEXITY = 30

# Harus sama dengan final configuration.
FINAL_SVM_C = FINAL_MODEL_CONFIG["svm"]["C"]


# ============================================================
# UTILITIES
# ============================================================

LABEL_ORDER = ["negatif", "netral", "positif"]

DISPLAY = {
    "negatif": "Negatif",
    "netral": "Netral",
    "positif": "Positif",
}


def normalize_label(value: str) -> str:
    value = str(value).strip().lower()
    aliases = {
        "negative": "negatif",
        "neutral": "netral",
        "positive": "positif",
    }
    return aliases.get(value, value)


def save_figure(fig, path: Path):
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    print(f"[SAVE] {path}")


def add_footer(fig, text: str):
    fig.text(
        0.5,
        0.012,
        text,
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="0.25",
    )


def add_info_box(ax, text: str, loc="upper right", fontsize=8.5):
    """
    Menambahkan kotak informasi pada axes 2D maupun 3D.

    Pada Matplotlib, Axes3D.text() membutuhkan koordinat x, y, z.
    Karena kotak informasi ditempatkan relatif terhadap area axes,
    gunakan text2D() untuk axes 3D.
    """
    x = 0.985 if loc == "upper right" else 0.015
    ha = "right" if loc == "upper right" else "left"

    kwargs = dict(
        transform=ax.transAxes,
        ha=ha,
        va="top",
        fontsize=fontsize,
        bbox=dict(
            boxstyle="round,pad=0.45",
            facecolor="white",
            edgecolor="0.55",
            alpha=0.92,
        ),
    )

    if hasattr(ax, "text2D"):
        # Axes3D
        ax.text2D(
            x,
            0.985,
            text,
            **kwargs,
        )
    else:
        # Axes 2D
        ax.text(
            x,
            0.985,
            text,
            **kwargs,
        )


# ============================================================
# PERBAIKAN AXES 3D
# ============================================================
# Axes3D.text() membutuhkan x, y, z.
# Kotak informasi pada grafik 3D menggunakan ax.text2D().
#
# ============================================================
# LOAD DATA + FINAL PIPELINE
# ============================================================

def load_data():
    if not DATASET.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATASET}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model final tidak ditemukan: {MODEL_PATH}"
        )

    df = pd.read_csv(DATASET)

    required = {"processed_text", "sentiment_label_final"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Kolom dataset kurang: {sorted(missing)}"
        )

    df = df[
        df["processed_text"].notna()
        & df["processed_text"].astype(str).str.strip().ne("")
    ].copy()

    df["label"] = df["sentiment_label_final"].map(normalize_label)

    if set(df["label"].unique()) != set(LABEL_ORDER):
        raise ValueError(
            f"Label tidak sesuai: {sorted(df['label'].unique())}"
        )

    pipeline = joblib.load(MODEL_PATH)

    if not hasattr(pipeline, "named_steps"):
        raise ValueError("final_pipeline.joblib bukan sklearn Pipeline.")

    print(f"[DATA] Canonical rows : {len(df)}")
    print(
        "[DATA] Distribusi     : "
        f"{df['label'].value_counts().to_dict()}"
    )
    print(
        f"[MODEL] Pipeline steps: "
        f"{list(pipeline.named_steps.keys())}"
    )

    return df, pipeline


# ============================================================
# CANONICAL DEVELOPMENT / HOLDOUT SPLIT
# ============================================================

def make_canonical_split(df):
    development, holdout = stage5_split(False)
    result = []
    for partition in (development, holdout):
        rows = df.loc[partition["dataset_index"]]
        if rows["processed_text"].tolist() != partition["processed_text"].tolist():
            raise ValueError("Teks visualisasi berbeda dari partisi Stage 5.")
        result.append(rows.reset_index(drop=True))
    return tuple(result)


# ============================================================
# FINAL TF-IDF TRANSFORMATION
# ============================================================

def transform_development(dev_df, pipeline):
    """
    Menggunakan transformer TF-IDF dari final_pipeline.
    Tidak melakukan fit ulang TF-IDF.
    """
    if "tfidf" not in pipeline.named_steps:
        raise ValueError(
            "Final pipeline tidak memiliki step 'tfidf'."
        )

    tfidf = pipeline.named_steps["tfidf"]

    X_dev = tfidf.transform(
        dev_df["processed_text"].astype(str)
    )

    print(f"[TF-IDF] Development docs : {X_dev.shape[0]}")
    print(f"[TF-IDF] Features          : {X_dev.shape[1]}")

    return X_dev


# ============================================================
# PCA
# ============================================================

def make_pca(X, sample_size):
    rng = np.random.RandomState(RANDOM_STATE)

    n = min(sample_size, X.shape[0])

    idx = rng.choice(
        X.shape[0],
        size=n,
        replace=False,
    )

    X_sample = X[idx]

    # PCA membutuhkan matriks dense.
    X_dense = (
        X_sample.toarray()
        if hasattr(X_sample, "toarray")
        else np.asarray(X_sample)
    )

    pca2 = PCA(
        n_components=2,
        random_state=RANDOM_STATE,
    )

    coords2 = pca2.fit_transform(X_dense)

    pca3 = PCA(
        n_components=3,
        random_state=RANDOM_STATE,
    )

    coords3 = pca3.fit_transform(X_dense)

    return (
        idx,
        coords2,
        coords3,
        pca2,
        pca3,
    )


def plot_pca_2d(coords, labels, pca2):
    fig, ax = plt.subplots(figsize=(12, 8))

    for label in LABEL_ORDER:
        mask = labels == label
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=35,
            alpha=0.68,
            label=DISPLAY[label],
        )

    ev1 = pca2.explained_variance_ratio_[0] * 100
    ev2 = pca2.explained_variance_ratio_[1] * 100
    ev_total = ev1 + ev2

    ax.set_title(
        "PCA 2D - Final TF-IDF Configuration",
        fontsize=17,
        pad=14,
    )

    ax.set_xlabel(
        f"Komponen Utama 1 ({ev1:.2f}% variansi)"
    )
    ax.set_ylabel(
        f"Komponen Utama 2 ({ev2:.2f}% variansi)"
    )

    counts = {
        label: int(np.sum(labels == label))
        for label in LABEL_ORDER
    }

    info = (
        f"Jumlah titik = {len(labels)}\n"
        f"Negatif = {counts['negatif']}\n"
        f"Netral = {counts['netral']}\n"
        f"Positif = {counts['positif']}\n"
        f"Variansi PC1+PC2 = {ev_total:.2f}%"
    )

    add_info_box(ax, info)

    ax.legend(title="Sentimen")
    ax.grid(alpha=0.20)

    add_footer(
        fig,
        "Keterangan: PCA mereduksi TF-IDF berdimensi tinggi menjadi 2 dimensi. "
        "Persentase pada sumbu menunjukkan proporsi variansi yang dipertahankan. "
        "Grafik ini bersifat eksploratif dan bukan evaluasi performa SVM."
    )

    fig.tight_layout(rect=[0, 0.055, 1, 1])

    save_figure(
        fig,
        OUTPUT_DIR / "01_pca_2d_dengan_keterangan.png",
    )

    return {
        "samples": len(labels),
        "explained_variance_pc1": float(ev1),
        "explained_variance_pc2": float(ev2),
        "explained_variance_total": float(ev_total),
        "class_counts": counts,
    }


def plot_pca_3d(coords, labels, pca3):
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")

    for label in LABEL_ORDER:
        mask = labels == label
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            coords[mask, 2],
            s=30,
            alpha=0.68,
            label=DISPLAY[label],
        )

    ev = pca3.explained_variance_ratio_ * 100
    total = float(ev.sum())

    ax.set_title(
        "PCA 3D - Final TF-IDF Configuration",
        fontsize=17,
        pad=16,
    )

    ax.set_xlabel(f"PC1 ({ev[0]:.2f}%)")
    ax.set_ylabel(f"PC2 ({ev[1]:.2f}%)")
    ax.set_zlabel(f"PC3 ({ev[2]:.2f}%)")

    info = (
        f"Jumlah titik = {len(labels)}\n"
        f"PC1 = {ev[0]:.2f}%\n"
        f"PC2 = {ev[1]:.2f}%\n"
        f"PC3 = {ev[2]:.2f}%\n"
        f"Total 3 komponen = {total:.2f}%"
    )

    add_info_box(ax, info)

    ax.legend(title="Sentimen")

    add_footer(
        fig,
        "Keterangan: PCA 3D digunakan untuk melihat struktur persebaran "
        "kelas pada tiga komponen utama. Nilai persen menunjukkan variansi "
        "yang dijelaskan oleh masing-masing komponen."
    )

    fig.tight_layout(rect=[0, 0.045, 1, 1])

    save_figure(
        fig,
        OUTPUT_DIR / "02_pca_3d_dengan_keterangan.png",
    )

    return {
        "samples": len(labels),
        "explained_variance": [float(x) for x in ev],
        "total_explained_variance": total,
    }


# ============================================================
# t-SNE
# ============================================================

def make_tsne(X_dev, dev_labels):
    rng = np.random.RandomState(RANDOM_STATE)

    n = min(TSNE_SAMPLE_SIZE, X_dev.shape[0])

    idx = rng.choice(
        X_dev.shape[0],
        size=n,
        replace=False,
    )

    X_sample = X_dev[idx]
    labels = dev_labels[idx]

    # SVD 50 dimensi sebelum t-SNE agar lebih stabil dan ringan.
    n_svd = min(
        50,
        X_sample.shape[0] - 1,
        X_sample.shape[1] - 1,
    )

    from sklearn.decomposition import TruncatedSVD

    svd = TruncatedSVD(
        n_components=n_svd,
        random_state=RANDOM_STATE,
    )

    X_svd = svd.fit_transform(X_sample)

    perplexity = min(
        TSNE_PERPLEXITY,
        max(5, (n - 1) // 10),
    )

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        random_state=RANDOM_STATE,
        learning_rate="auto",
        max_iter=1000,
    )

    coords = tsne.fit_transform(X_svd)

    return idx, labels, coords, perplexity, n_svd


def plot_tsne(coords, labels, perplexity, n_svd):
    fig, ax = plt.subplots(figsize=(12, 8))

    for label in LABEL_ORDER:
        mask = labels == label
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=35,
            alpha=0.68,
            label=DISPLAY[label],
        )

    counts = {
        label: int(np.sum(labels == label))
        for label in LABEL_ORDER
    }

    info = (
        f"Sampel = {len(labels)}\n"
        f"Perplexity = {perplexity}\n"
        f"Pra-t-SNE SVD = {n_svd} komponen\n"
        f"Random state = {RANDOM_STATE}\n"
        f"Negatif = {counts['negatif']}\n"
        f"Netral = {counts['netral']}\n"
        f"Positif = {counts['positif']}"
    )

    add_info_box(ax, info)

    ax.set_title(
        f"t-SNE 2D - Final TF-IDF Configuration "
        f"(perplexity={perplexity})",
        fontsize=17,
        pad=14,
    )

    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")

    ax.legend(title="Sentimen")
    ax.grid(alpha=0.20)

    add_footer(
        fig,
        "Keterangan: t-SNE digunakan untuk visualisasi struktur lokal data. "
        "Nilai sumbu t-SNE tidak memiliki makna satuan langsung dan tidak "
        "digunakan sebagai ukuran akurasi atau kualitas model."
    )

    fig.tight_layout(rect=[0, 0.055, 1, 1])

    save_figure(
        fig,
        OUTPUT_DIR / "03_tsne_2d_dengan_keterangan.png",
    )


# ============================================================
# PCA VS t-SNE
# ============================================================

def plot_pca_vs_tsne(
    X_sample,
    labels,
    tsne_coords,
    perplexity,
):
    X_dense = (
        X_sample.toarray()
        if hasattr(X_sample, "toarray")
        else np.asarray(X_sample)
    )

    pca = PCA(
        n_components=2,
        random_state=RANDOM_STATE,
    )

    pca_coords = pca.fit_transform(X_dense)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 7),
    )

    for label in LABEL_ORDER:
        mask = labels == label

        axes[0].scatter(
            pca_coords[mask, 0],
            pca_coords[mask, 1],
            s=30,
            alpha=0.68,
            label=DISPLAY[label],
        )

        axes[1].scatter(
            tsne_coords[mask, 0],
            tsne_coords[mask, 1],
            s=30,
            alpha=0.68,
            label=DISPLAY[label],
        )

    ev = pca.explained_variance_ratio_ * 100

    axes[0].set_title(
        f"PCA 2D\nPC1={ev[0]:.2f}% | PC2={ev[1]:.2f}%"
    )
    axes[0].set_xlabel("Komponen Utama 1")
    axes[0].set_ylabel("Komponen Utama 2")

    axes[1].set_title(
        f"t-SNE 2D\nPerplexity={perplexity}"
    )
    axes[1].set_xlabel("t-SNE 1")
    axes[1].set_ylabel("t-SNE 2")

    for ax in axes:
        ax.grid(alpha=0.20)
        ax.legend(title="Sentimen")

    fig.suptitle(
        "Perbandingan PCA dan t-SNE - Final TF-IDF",
        fontsize=18,
    )

    add_footer(
        fig,
        "Keterangan: PCA mempertahankan variasi global sebanyak mungkin, "
        "sedangkan t-SNE terutama menonjolkan struktur lokal. Kedua grafik "
        "bersifat eksploratif dan tidak boleh ditafsirkan sebagai confusion "
        "matrix atau ukuran performa klasifikasi."
    )

    fig.tight_layout(rect=[0, 0.055, 1, 0.94])

    save_figure(
        fig,
        OUTPUT_DIR / "04_pca_vs_tsne_dengan_keterangan.png",
    )


# ============================================================
# SVM 2D: POSITIF VS NEGATIF
# ============================================================

def train_svm_2d(X_binary, labels_binary):
    """
    Melatih Linear SVM khusus visualisasi pada koordinat PCA 2D.
    """
    y = np.where(
        labels_binary == "positif",
        1,
        -1,
    )

    svm = SVC(
        kernel="linear",
        C=FINAL_SVM_C,
    )

    svm.fit(X_binary, y)

    pred = svm.predict(X_binary)

    accuracy = accuracy_score(y, pred)
    macro_f1 = f1_score(
        y,
        pred,
        average="macro",
    )

    w = svm.coef_[0].astype(float)
    b = float(svm.intercept_[0])

    norm_w = float(np.linalg.norm(w))

    if norm_w <= 1e-12:
        raise ValueError("||w|| terlalu kecil.")

    half_margin = 1.0 / norm_w
    margin_width = 2.0 / norm_w

    return {
        "model": svm,
        "y": y,
        "prediction": pred,
        "w": w,
        "b": b,
        "norm_w": norm_w,
        "half_margin": half_margin,
        "margin_width": margin_width,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    }


def plot_svm_2d(
    coords,
    labels,
    pca,
    svm_result,
):
    svm = svm_result["model"]
    y = svm_result["y"]
    w = svm_result["w"]
    b = svm_result["b"]

    norm_w = svm_result["norm_w"]
    half_margin = svm_result["half_margin"]
    margin_width = svm_result["margin_width"]

    accuracy = svm_result["accuracy"]
    macro_f1 = svm_result["macro_f1"]

    fig, ax = plt.subplots(
        figsize=(15, 10)
    )

    neg = y == -1
    pos = y == 1

    ax.scatter(
        coords[neg, 0],
        coords[neg, 1],
        s=34,
        alpha=0.58,
        label=f"Negatif ({np.sum(neg)} data)",
    )

    ax.scatter(
        coords[pos, 0],
        coords[pos, 1],
        s=34,
        alpha=0.58,
        label=f"Positif ({np.sum(pos)} data)",
    )

    # --------------------------------------------------------
    # Support vector
    # --------------------------------------------------------

    support_mask = np.zeros(
        len(y),
        dtype=bool,
    )

    support_mask[svm.support_] = True

    ax.scatter(
        coords[support_mask, 0],
        coords[support_mask, 1],
        s=105,
        facecolors="none",
        edgecolors="black",
        linewidths=1.25,
        label=(
            f"Support vector "
            f"({len(svm.support_)} data)"
        ),
    )

    # --------------------------------------------------------
    # Hyperplane dan margin
    # --------------------------------------------------------

    x_min = float(coords[:, 0].min())
    x_max = float(coords[:, 0].max())

    pad_x = max(
        (x_max - x_min) * 0.08,
        0.02,
    )

    x_line = np.linspace(
        x_min - pad_x,
        x_max + pad_x,
        600,
    )

    def boundary(level):
        if abs(w[1]) <= 1e-12:
            return None

        return (
            level
            - b
            - w[0] * x_line
        ) / w[1]

    y_hyper = boundary(0)
    y_margin_pos = boundary(1)
    y_margin_neg = boundary(-1)

    if y_hyper is not None:
        ax.plot(
            x_line,
            y_hyper,
            linewidth=2.8,
            label=r"Hyperplane: $w^Tx+b=0$",
        )

        ax.plot(
            x_line,
            y_margin_pos,
            linestyle="--",
            linewidth=2.0,
            label=r"Margin: $w^Tx+b=+1$",
        )

        ax.plot(
            x_line,
            y_margin_neg,
            linestyle="--",
            linewidth=2.0,
            label=r"Margin: $w^Tx+b=-1$",
        )

        # Posisi label dibuat berbeda agar tidak menumpuk.
        mid = len(x_line) // 2

        ax.annotate(
            r"$w^Tx+b=0$",
            xy=(x_line[mid], y_hyper[mid]),
            xytext=(12, 10),
            textcoords="offset points",
            fontsize=10,
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="white",
                alpha=0.88,
            ),
        )

        ax.annotate(
            r"$w^Tx+b=+1$",
            xy=(x_line[mid], y_margin_pos[mid]),
            xytext=(12, 10),
            textcoords="offset points",
            fontsize=9,
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="white",
                alpha=0.88,
            ),
        )

        ax.annotate(
            r"$w^Tx+b=-1$",
            xy=(x_line[mid], y_margin_neg[mid]),
            xytext=(12, -18),
            textcoords="offset points",
            fontsize=9,
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="white",
                alpha=0.88,
            ),
        )

    # --------------------------------------------------------
    # Nilai perhitungan
    # --------------------------------------------------------

    ev = pca.explained_variance_ratio_ * 100

    equation = (
        f"{w[0]:.4f}x₁ + "
        f"{w[1]:.4f}x₂ + "
        f"{b:.4f} = 0"
    )

    support_ratio = (
        len(svm.support_) / len(y) * 100
    )

    info = (
        "SVM 2D KHUSUS VISUALISASI\n"
        "--------------------------\n"
        f"Kernel = Linear\n"
        f"C = {FINAL_SVM_C:.2f}\n"
        f"Data = {len(y)}\n"
        f"Negatif = {np.sum(neg)}\n"
        f"Positif = {np.sum(pos)}\n"
        f"Support vector = {len(svm.support_)} "
        f"({support_ratio:.2f}%)\n"
        f"Accuracy diagnostik = {accuracy:.4f} "
        f"({accuracy*100:.2f}%)\n"
        f"Macro F1 diagnostik = {macro_f1:.4f} "
        f"({macro_f1*100:.2f}%)\n\n"
        f"w = [{w[0]:.4f}, {w[1]:.4f}]\n"
        f"b = {b:.4f}\n"
        f"||w|| = {norm_w:.4f}\n"
        f"Half-margin = 1/||w|| = {half_margin:.4f}\n"
        f"Lebar margin = 2/||w|| = {margin_width:.4f}\n\n"
        f"Persamaan:\n"
        f"{equation}\n\n"
        f"PCA 1 = {ev[0]:.2f}%\n"
        f"PCA 2 = {ev[1]:.2f}%"
    )

    add_info_box(
        ax,
        info,
        loc="upper right",
        fontsize=8.5,
    )

    ax.set_title(
        "Visualisasi Pendukung SVM 2D\n"
        "Sentimen Positif vs Negatif: "
        "Hyperplane, Margin, dan Support Vector",
        fontsize=16,
        pad=14,
    )

    ax.set_xlabel(
        f"Komponen PCA 1 ({ev[0]:.2f}% variansi)"
    )

    ax.set_ylabel(
        f"Komponen PCA 2 ({ev[1]:.2f}% variansi)"
    )

    ax.grid(alpha=0.20)

    # Legenda ditempatkan di bawah agar tidak menutupi data.
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        frameon=True,
    )

    add_footer(
        fig,
        "Keterangan: lingkaran hitam = support vector; "
        "garis penuh = hyperplane wᵀx+b=0; "
        "garis putus-putus = batas margin wᵀx+b=±1. "
        "Lebar margin dihitung 2/||w||. "
        "SVM 2D ini adalah model pendukung visualisasi, bukan model multiclass final.",
    )

    fig.tight_layout(rect=[0, 0.09, 1, 1])

    save_figure(
        fig,
        OUTPUT_DIR / "05_svm_2d_hyperplane_margin_support_vector.png",
    )


# ============================================================
# MAIN
# ============================================================

def main():
    warnings.filterwarnings(
        "ignore",
        message="X does not have valid feature names",
    )

    print("=" * 90)
    print("FINAL VISUALIZATION: PCA + t-SNE + SVM 2D")
    print("=" * 90)

    # --------------------------------------------------------
    # 1. Load
    # --------------------------------------------------------

    df, pipeline = load_data()

    # --------------------------------------------------------
    # 2. Canonical split
    # --------------------------------------------------------

    dev_df, holdout_df = make_canonical_split(df)

    print(
        f"[SPLIT] Development = {len(dev_df)} | "
        f"Holdout = {len(holdout_df)} (tidak digunakan)"
    )

    # --------------------------------------------------------
    # 3. Final TF-IDF transform
    # --------------------------------------------------------

    X_dev = transform_development(
        dev_df,
        pipeline,
    )

    y_dev = dev_df["label"].to_numpy()

    # --------------------------------------------------------
    # 4. PCA
    # --------------------------------------------------------

    (
        pca_idx,
        pca2_coords,
        pca3_coords,
        pca2,
        pca3,
    ) = make_pca(
        X_dev,
        PCA_SAMPLE_SIZE,
    )

    pca_labels = y_dev[pca_idx]

    print(
        "[PCA] PC1 = "
        f"{pca2.explained_variance_ratio_[0] * 100:.2f}% | "
        "PC2 = "
        f"{pca2.explained_variance_ratio_[1] * 100:.2f}%"
    )

    pca_report = plot_pca_2d(
        pca2_coords,
        pca_labels,
        pca2,
    )

    pca3_report = plot_pca_3d(
        pca3_coords,
        pca_labels,
        pca3,
    )

    # --------------------------------------------------------
    # 5. t-SNE
    # --------------------------------------------------------

    (
        tsne_idx,
        tsne_labels,
        tsne_coords,
        perplexity,
        n_svd,
    ) = make_tsne(
        X_dev,
        y_dev,
    )

    plot_tsne(
        tsne_coords,
        tsne_labels,
        perplexity,
        n_svd,
    )

    # --------------------------------------------------------
    # 6. PCA vs t-SNE
    # --------------------------------------------------------

    X_tsne = X_dev[tsne_idx]

    plot_pca_vs_tsne(
        X_tsne,
        tsne_labels,
        tsne_coords,
        perplexity,
    )

    # --------------------------------------------------------
    # 7. SVM 2D
    # --------------------------------------------------------

    # PENTING:
    # Binary filter dilakukan SETELAH canonical development split.
    # Jadi canonical holdout tetap benar-benar terpisah.
    binary_mask = np.isin(
        y_dev,
        ["negatif", "positif"],
    )

    X_binary_tfidf = X_dev[binary_mask]
    y_binary = y_dev[binary_mask]

    # PCA khusus untuk binary SVM visualization.
    X_binary_dense = X_binary_tfidf.toarray()

    binary_pca = PCA(
        n_components=2,
        random_state=RANDOM_STATE,
    )

    X_binary_2d = binary_pca.fit_transform(
        X_binary_dense
    )

    svm_result = train_svm_2d(
        X_binary_2d,
        y_binary,
    )

    print(
        f"[SVM 2D] Binary development rows = "
        f"{len(y_binary)}"
    )
    print(
        f"[SVM 2D] Support vectors = "
        f"{len(svm_result['model'].support_)}"
    )
    print(
        f"[SVM 2D] ||w|| = "
        f"{svm_result['norm_w']:.6f}"
    )
    print(
        f"[SVM 2D] Margin width = "
        f"{svm_result['margin_width']:.6f}"
    )

    plot_svm_2d(
        X_binary_2d,
        y_binary,
        binary_pca,
        svm_result,
    )

    # --------------------------------------------------------
    # 8. Report
    # --------------------------------------------------------

    report = {
        "purpose": (
            "Visualisasi eksploratif PCA/t-SNE dan visualisasi pendukung "
            "SVM 2D."
        ),
        "dataset": str(DATASET),
        "canonical_rows": int(len(df)),
        "development_rows": int(len(dev_df)),
        "holdout_rows_excluded": int(len(holdout_df)),
        "holdout_used": False,
        "random_state": RANDOM_STATE,
        "tfidf_source": "models/final/final_pipeline.joblib",
        "pca_visualization": pca_report,
        "pca_3d_visualization": pca3_report,
        "tsne": {
            "samples": int(len(tsne_labels)),
            "perplexity": int(perplexity),
            "pre_tsne_svd_components": int(n_svd),
        },
        "svm_2d_visualization": {
            "purpose": (
                "Binary Linear SVM khusus visualisasi positif vs negatif."
            ),
            "classes": ["negatif", "positif"],
            "kernel": "linear",
            "C": FINAL_SVM_C,
            "samples": int(len(y_binary)),
            "negative_samples": int(np.sum(y_binary == "negatif")),
            "positive_samples": int(np.sum(y_binary == "positif")),
            "support_vectors": int(
                len(svm_result["model"].support_)
            ),
            "support_vector_ratio": float(
                len(svm_result["model"].support_)
                / len(y_binary)
            ),
            "accuracy_diagnostic": float(
                svm_result["accuracy"]
            ),
            "macro_f1_diagnostic": float(
                svm_result["macro_f1"]
            ),
            "w": [
                float(x)
                for x in svm_result["w"]
            ],
            "b": float(svm_result["b"]),
            "norm_w": float(svm_result["norm_w"]),
            "half_margin": float(
                svm_result["half_margin"]
            ),
            "margin_width": float(
                svm_result["margin_width"]
            ),
            "pca_explained_variance": [
                float(x)
                for x in binary_pca.explained_variance_ratio_
            ],
        },
        "methodological_note": (
            "PCA/t-SNE adalah visualisasi eksploratif. "
            "SVM 2D bukan model multiclass final. "
            "Holdout 612 baris tidak digunakan."
        ),
    }

    report_path = (
        OUTPUT_DIR / "final_visualization_report.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 90)
    print("[PASS] Semua visualisasi final selesai.")
    print(f"[OUTPUT] {OUTPUT_DIR}")
    print(f"[REPORT] {report_path}")
    print("[INFO] Tidak mengubah final_pipeline.joblib.")
    print("[INFO] Tidak mengubah best_config.json.")
    print("[INFO] Holdout 612 baris tidak digunakan.")
    print("=" * 90)


if __name__ == "__main__":
    main()
