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
- SVM 2D memakai kelas positif dan negatif dengan bobot kelas seimbang.
- Holdout canonical 20% TIDAK digunakan.
- TF-IDF untuk SVM 2D diambil dari final_pipeline.joblib pada development
  sehingga representasi TF-IDF konsisten dengan model final.
- PCA/t-SNE hanya visualisasi eksploratif, bukan metrik evaluasi.
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
from shutil import copy2
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


# ============================================================
# PATH & CONFIG
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.run_pipeline import STAGE5_HOLDOUT
from pipeline.tfidf_analysis import load_fitted_pipeline
from scripts.experiments.common import load_development_cohort
from shared.final_config import (
    FINAL_PIPELINE_PATH,
    LABEL_COLUMN,
    RANDOM_STATE,
    TEXT_COLUMN,
    model_configuration_sha256,
    verify_best_config_agrees,
)

OUTPUT_DIR = ROOT / "output" / "visualization_test" / "final_explained"

PCA_SAMPLE_SIZE = 1200
TSNE_SAMPLE_SIZE = 600
TSNE_PERPLEXITY = 30

SVM_2D_CLASS_WEIGHT = "balanced"


# ============================================================
# UTILITIES
# ============================================================

LABEL_ORDER = ["negatif", "netral", "positif"]

DISPLAY = {
    "negatif": "Negatif",
    "netral": "Netral",
    "positif": "Positif",
}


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


def load_visualization_inputs():
    lock = verify_best_config_agrees()
    df, development_ids, identity, dataset_path = load_development_cohort(split_dir=STAGE5_HOLDOUT.parent)
    if lock.get("input_identity") != identity:
        raise ValueError("Konfigurasi terkunci berbeda dari dataset atau split Stage 5 aktif.")
    training_identity = {
        **{key: identity[key] for key in ("dataset_sha256", "development_sha256", "holdout_sha256")},
        "config_sha256": model_configuration_sha256(),
    }
    pipeline, tfidf = load_fitted_pipeline(
        FINAL_PIPELINE_PATH, training_identity, df["preprocessing_version"].iloc[0],
    )
    development = df.iloc[development_ids]
    print(f"[DATA] Canonical rows : {len(df)}")
    print(f"[DATA] Distribusi     : {df[LABEL_COLUMN].value_counts().to_dict()}")
    print(f"[MODEL] Pipeline steps: {list(pipeline.named_steps)}")
    print(f"[SPLIT] Development = {len(development)} | Holdout disisihkan = {identity['holdout_rows']}")
    return development, identity, dataset_path, lock["model"], tfidf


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

    pca = PCA(n_components=3, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_dense)
    return idx, coords, pca


def plot_pca_2d(coords, labels, pca2, output_dir):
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
        output_dir / "01_pca_2d_dengan_keterangan.png",
    )

    return {
        "samples": len(labels),
        "explained_variance_pc1": float(ev1),
        "explained_variance_pc2": float(ev2),
        "explained_variance_total": float(ev_total),
        "class_counts": counts,
    }


def plot_pca_3d(coords, labels, pca3, output_dir):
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
        output_dir / "02_pca_3d_dengan_keterangan.png",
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

    if n_svd < 2:
        raise ValueError("t-SNE memerlukan setidaknya tiga dokumen dan tiga fitur TF-IDF.")
    svd = TruncatedSVD(
        n_components=n_svd,
        random_state=RANDOM_STATE,
    )

    X_svd = svd.fit_transform(X_sample)

    perplexity = min(
        TSNE_PERPLEXITY,
        n - 1,
        max(5, (n - 1) // 10),
    )

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        random_state=RANDOM_STATE,
        learning_rate="auto",
        max_iter=1000,
        n_jobs=1,
    )

    # scikit-learn membaca OMP_NUM_THREADS sebelum meminta jumlah core ke loky.
    # Batasi thread hanya selama t-SNE agar Windows tidak perlu menjalankan WMIC.
    previous = os.environ.get("OMP_NUM_THREADS")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        with threadpool_limits(limits=1, user_api="openmp"):
            coords = tsne.fit_transform(X_svd)
    finally:
        if previous is None:
            os.environ.pop("OMP_NUM_THREADS", None)

    return idx, labels, coords, perplexity, n_svd


def plot_tsne(coords, labels, perplexity, n_svd, output_dir):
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
        output_dir / "03_tsne_2d_dengan_keterangan.png",
    )


# ============================================================
# PCA VS t-SNE
# ============================================================

def plot_pca_vs_tsne(
    X_sample,
    labels,
    tsne_coords,
    perplexity,
    output_dir,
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
        output_dir / "04_pca_vs_tsne_dengan_keterangan.png",
    )


# ============================================================
# SVM 2D: POSITIF VS NEGATIF
# ============================================================

def train_svm_2d(coords, labels, c):
    """Latih SVM linear berbobot seimbang pada dua komponen PCA."""
    svm = SVC(kernel="linear", C=c, class_weight=SVM_2D_CLASS_WEIGHT)
    svm.fit(coords, labels)
    predictions = svm.predict(coords)
    w = svm.coef_[0]
    norm_w = float(np.linalg.norm(w))

    return svm, {
        "accuracy_diagnostic": float(accuracy_score(labels, predictions)),
        "balanced_accuracy_diagnostic": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1_diagnostic": float(f1_score(labels, predictions, average="macro")),
        "predicted_class_counts": {label: int(np.sum(predictions == label)) for label in svm.classes_},
        "w": w.tolist(),
        "b": float(svm.intercept_[0]),
        "norm_w": norm_w,
        "half_margin": 1 / norm_w if norm_w else None,
        "margin_width": 2 / norm_w if norm_w else None,
    }


def svm_boundaries_in_view(w, b, x_limits, y_limits):
    """Batasi garis keputusan dan margin ke area tampilan sebaran data."""
    limits = np.asarray([x_limits, y_limits])
    w = np.asarray(w)
    corner_scores = limits[0, :, None] * w[0] + limits[1, None, :] * w[1] + b
    low, high = corner_scores.min(), corner_scores.max()
    solved = int(np.argmax(np.abs(w)))
    independent = 1 - solved
    for level in (0, 1, -1):
        if low < level < high:
            points = np.empty((2, 2))
            points[:, independent] = limits[independent]
            points[:, solved] = (level - b - w[independent] * points[:, independent]) / w[solved]
            yield level, points


def plot_svm_2d(coords, labels, pca, svm, diagnostics, output_dir):
    fig, ax = plt.subplots(figsize=(12, 9))
    for label, color, opacity in (("positif", "#1C658D", 0.35), ("negatif", "#B83C2A", 0.65)):
        mask = labels == label
        ax.scatter(*coords[mask].T, s=27, alpha=opacity, color=color,
                   label=f"{DISPLAY[label]} ({mask.sum():,})")

    ax.scatter(*coords[svm.support_].T, s=50, alpha=0.28, facecolors="none",
               edgecolors="#20272C", linewidths=0.7, label=f"Support vector ({len(svm.support_):,})")

    # Pertahankan skala sumbu dari data agar garis jauh tidak memperkecil sebaran.
    ax.set_xlim(ax.get_xlim())
    ax.set_ylim(ax.get_ylim())
    ax.set_aspect("equal", adjustable="box")
    visible = []
    for level, points in svm_boundaries_in_view(diagnostics["w"], diagnostics["b"], ax.get_xlim(), ax.get_ylim()):
        style = "-" if level == 0 else "--"
        level_name = str(level) if level == 0 else f"{level:+d}"
        ax.plot(*points.T, linestyle=style, color="#342452", linewidth=1.7,
                label=rf"$w^Tx+b={level_name}$")
        visible.append(level)

    ev = pca.explained_variance_ratio_ * 100
    w1, w2 = diagnostics["w"]
    b = diagnostics["b"]
    margin = diagnostics["margin_width"]
    margin_text = "tidak terdefinisi" if margin is None else f"{margin:.4g} unit PCA"
    subtext = "" if 0 in visible else "\nGaris keputusan di luar area sebaran."
    info = (
        f"SVM linear berbobot seimbang, C={svm.C:g}\n"
        f"Persamaan: {w1:.4g}x₁ {w2:+.4g}x₂ {b:+.4g} = 0\n"
        f"||w|| = {diagnostics['norm_w']:.4g}\n"
        f"Lebar margin = {margin_text}\n"
        f"Balanced accuracy latih = {diagnostics['balanced_accuracy_diagnostic']:.2%}\n"
        f"Macro F1 latih = {diagnostics['macro_f1_diagnostic']:.2%}"
        f"{subtext}"
    )
    add_info_box(ax, info)
    ax.set_title("SVM linear pada PCA 2D | Positif dan Negatif", fontsize=16, pad=14)
    ax.set_xlabel(f"Komponen PCA 1 ({ev[0]:.2f}% variansi)")
    ax.set_ylabel(f"Komponen PCA 2 ({ev[1]:.2f}% variansi)")
    ax.grid(alpha=0.20)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    add_footer(
        fig,
        "Lingkaran menandai support vector. Garis penuh menandai batas keputusan dan garis putus-putus menandai margin.\n"
        "Skor dihitung pada data development yang dipakai melatih SVM 2D khusus ilustrasi.",
    )
    fig.tight_layout(rect=[0, 0.09, 1, 1])
    save_figure(fig, output_dir / "05_svm_2d_hyperplane_margin_support_vector.png")
    return visible


def main():
    print("=" * 90)
    print("FINAL VISUALIZATION: PCA + t-SNE + SVM 2D")
    print("=" * 90)

    development, identity, dataset_path, final_model, tfidf = load_visualization_inputs()
    output_archive = ROOT / "output" / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f_pca_tsne_svm_2d")
    output_archive.mkdir(parents=True, exist_ok=False)

    X_dev = tfidf.transform(development[TEXT_COLUMN])
    y_dev = development[LABEL_COLUMN].to_numpy()
    print(f"[TF-IDF] Development docs : {X_dev.shape[0]}")
    print(f"[TF-IDF] Features          : {X_dev.shape[1]}")

    pca_idx, pca_coords, pca = make_pca(X_dev, PCA_SAMPLE_SIZE)
    pca_labels = y_dev[pca_idx]
    pca_report = plot_pca_2d(pca_coords[:, :2], pca_labels, pca, output_archive)
    pca3_report = plot_pca_3d(pca_coords, pca_labels, pca, output_archive)
    print(
        f"[PCA] PC1 = {pca_report['explained_variance_pc1']:.2f}% | "
        f"PC2 = {pca_report['explained_variance_pc2']:.2f}%"
    )

    tsne_idx, tsne_labels, tsne_coords, perplexity, n_svd = make_tsne(X_dev, y_dev)
    plot_tsne(tsne_coords, tsne_labels, perplexity, n_svd, output_archive)
    plot_pca_vs_tsne(X_dev[tsne_idx], tsne_labels, tsne_coords, perplexity, output_archive)

    binary_mask = np.isin(y_dev, ["negatif", "positif"])
    y_binary = y_dev[binary_mask]
    binary_pca = PCA(n_components=2, random_state=RANDOM_STATE)
    binary_coords = binary_pca.fit_transform(X_dev[binary_mask].toarray())
    svm, diagnostics = train_svm_2d(binary_coords, y_binary, final_model["svm"]["C"])
    visible = plot_svm_2d(binary_coords, y_binary, binary_pca, svm, diagnostics, output_archive)
    print(f"[SVM 2D] Binary development rows = {len(y_binary)}")
    print(f"[SVM 2D] Support vectors = {len(svm.support_)}")
    print(f"[SVM 2D] ||w|| = {diagnostics['norm_w']:.6g}")
    print(f"[SVM 2D] Margin width (unit PCA) = {diagnostics['margin_width']}")

    report = {
        "purpose": "Visualisasi eksploratif PCA, t-SNE, dan SVM linear biner pada dua komponen PCA.",
        "dataset": str(dataset_path),
        "canonical_rows": identity["dataset_rows"],
        "development_rows": identity["development_rows"],
        "holdout_rows_excluded": identity["holdout_rows"],
        "holdout_used": False,
        "input_identity": identity,
        "random_state": RANDOM_STATE,
        "tfidf_source": FINAL_PIPELINE_PATH.relative_to(ROOT).as_posix(),
        "tfidf_features": X_dev.shape[1],
        "final_model_configuration": final_model,
        "model_configuration_sha256": model_configuration_sha256(),
        "pca_visualization": pca_report,
        "pca_3d_visualization": pca3_report,
        "tsne": {
            "samples": len(tsne_labels),
            "perplexity": perplexity,
            "pre_tsne_svd_components": n_svd,
            "class_counts": {label: int(np.sum(tsne_labels == label)) for label in LABEL_ORDER},
        },
        "svm_2d_visualization": {
            "purpose": "Ilustrasi hyperplane, margin, dan support vector di ruang PCA 2D.",
            "classes": svm.classes_.tolist(),
            "kernel": svm.kernel,
            "C": svm.C,
            "class_weight": svm.class_weight,
            "samples": len(y_binary),
            "negative_samples": int(np.sum(y_binary == "negatif")),
            "positive_samples": int(np.sum(y_binary == "positif")),
            "support_vectors": len(svm.support_),
            "support_vector_ratio": len(svm.support_) / len(y_binary),
            "pca_explained_variance": binary_pca.explained_variance_ratio_.tolist(),
            "diagnostic_score_scope": "development_in_sample",
            "visible_decision_levels": visible,
            **diagnostics,
        },
        "methodological_note": (
            "PCA dan t-SNE menggunakan TF-IDF terlatih pada sampel development. "
            "SVM 2D dilatih terpisah dengan bobot kelas seimbang. "
            f"Sebanyak {identity['holdout_rows']} ulasan holdout disisihkan dari visualisasi."
        ),
    }
    report_name = "final_visualization_report.json"
    (output_archive / report_name).write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8",
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in output_archive.iterdir():
        copy2(path, OUTPUT_DIR / path.name)

    print(f"\n[PASS] Lima visualisasi selesai. Holdout disisihkan: {identity['holdout_rows']} ulasan.")
    print(f"[OUTPUT] {OUTPUT_DIR}")
    print(f"[REPORT] {OUTPUT_DIR / report_name}")
    print(f"[ARSIP] {output_archive}")


if __name__ == "__main__":
    main()
