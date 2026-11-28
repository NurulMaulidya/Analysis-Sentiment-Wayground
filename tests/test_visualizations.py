from __future__ import annotations
"""
Final visualization test for Wayground sentiment analysis.

PENTING:
- Tidak melatih ulang SVM.
- Tidak mengubah final_pipeline.joblib atau best_config.json.
- Visualisasi PCA/t-SNE dibuat dari TF-IDF yang DI-FIT ulang pada development
  split (80%, random_state=42) hanya untuk visualisasi eksploratif.
- Parameter TF-IDF dikunci sama dengan konfigurasi final:
  max_features=1000, ngram_range=(1,1), sublinear_tf=False,
  min_df=2, max_df=0.9.
- Holdout 20% tidak dipakai untuk fitting TF-IDF visualisasi.
"""
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pipeline_output" / "stage3_final_labeled.csv"
MODEL = ROOT / "models" / "final" / "final_pipeline.joblib"
OUT = ROOT / "output" / "visualization_test"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
EXPECTED_ROWS = 3060
EXPECTED_LABELS = {"negatif", "netral", "positif"}
DEV_SIZE = 0.80
N_FULL = 1200
N_TSNE = 600

TFIDF_PARAMS = dict(
    max_features=1000,
    ngram_range=(1, 1),
    sublinear_tf=False,
    min_df=2,
    max_df=0.9,
)


def normalize_label(value: str) -> str:
    s = str(value).strip().lower()
    aliases = {
        "negatif": "negatif", "negative": "negatif",
        "netral": "netral", "neutral": "netral",
        "positif": "positif", "positive": "positif",
    }
    return aliases.get(s, s)


def load_data():
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA}")

    df = pd.read_csv(DATA)
    required = {"processed_text", "sentiment_label_final"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Kolom dataset kurang: {sorted(missing)}")

    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"Canonical dataset harus {EXPECTED_ROWS} baris, ditemukan {len(df)}."
        )

    df = df[
        df["processed_text"].notna()
        & df["processed_text"].astype(str).str.strip().ne("")
    ].copy()

    df["label_norm"] = df["sentiment_label_final"].map(normalize_label)

    if set(df["label_norm"].unique()) != EXPECTED_LABELS:
        raise ValueError(
            f"Label canonical tidak sesuai: "
            f"{sorted(df['label_norm'].unique())}"
        )

    print(f"[PASS] Canonical rows : {len(df)}")
    print(f"[PASS] Labels         : {df['label_norm'].value_counts().to_dict()}")
    return df


def inspect_model_artifact():
    """Audit ringan saja. Visualisasi tidak bergantung pada object model."""
    if not MODEL.exists():
        print(f"[WARN] final_pipeline.joblib tidak ditemukan: {MODEL}")
        return

    try:
        obj = joblib.load(MODEL)
        print(f"[INFO] final_pipeline type: {type(obj).__name__}")
        if hasattr(obj, "named_steps"):
            print(f"[INFO] pipeline steps: {list(obj.named_steps.keys())}")
        elif isinstance(obj, dict):
            print(f"[INFO] artifact dict keys: {list(obj.keys())[:20]}")
        else:
            print("[INFO] Artifact bukan sklearn Pipeline; tidak dipakai "
                  "untuk transformasi visualisasi.")
    except Exception as exc:
        print(f"[WARN] Artifact final tidak dapat dibaca: {type(exc).__name__}: {exc}")


def make_development_tfidf(df):
    """Rekonstruksi TF-IDF final pada development split, tanpa training SVM."""
    train_df, holdout_df = train_test_split(
        df,
        test_size=1.0 - DEV_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label_norm"],
    )

    texts = train_df["processed_text"].astype(str).tolist()
    y = train_df["label_norm"].to_numpy()

    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
    X = vectorizer.fit_transform(texts)

    print(f"[TF-IDF] Development docs : {X.shape[0]}")
    print(f"[TF-IDF] Features          : {X.shape[1]}")
    print(f"[TF-IDF] Holdout excluded  : {len(holdout_df)}")
    return train_df.reset_index(drop=True), X, y, vectorizer


def savefig(fig, path):
    if len(fig.axes) == 0:
        plt.close(fig)
        raise RuntimeError(f"Figure kosong: {path}")
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[PASS] Saved: {path}")


def reduce_svd(X, n_components):
    max_comp = min(n_components, X.shape[0] - 1, X.shape[1] - 1)
    if max_comp < 2:
        raise ValueError(f"Dimensi TF-IDF tidak cukup: {X.shape}")
    return TruncatedSVD(
        n_components=max_comp,
        random_state=RANDOM_STATE
    ).fit_transform(X)


def pca_2d(X):
    return reduce_svd(X, 2)


def tsne_2d(X):
    reduced = reduce_svd(X, min(50, X.shape[1] - 1, X.shape[0] - 1))
    perplexity = min(30, max(5, (len(reduced) - 1) // 10))
    coords = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        random_state=RANDOM_STATE,
        learning_rate="auto",
        max_iter=1000,
    ).fit_transform(reduced)
    return coords, perplexity


def scatter_by_label(ax, coords, y, title):
    for label in sorted(EXPECTED_LABELS):
        mask = y == label
        if mask.sum() == 0:
            raise ValueError(f"Tidak ada data untuk label {label}")
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=24,
            alpha=0.70,
            label=label.capitalize(),
        )
    ax.set_title(title)
    ax.grid(alpha=0.20)
    ax.legend(title="Sentimen")


def main():
    print("=" * 82)
    print("FINAL SVM VISUALIZATION TEST v2")
    print("=" * 82)

    df = load_data()
    inspect_model_artifact()

    print("\n[1] Reconstruct final TF-IDF on DEVELOPMENT only...")
    dev_df, X_dev, y_dev, vectorizer = make_development_tfidf(df)

    rng = np.random.RandomState(RANDOM_STATE)
    full_n = min(N_FULL, len(y_dev))
    idx_full = rng.choice(len(y_dev), size=full_n, replace=False)
    X = X_dev[idx_full]
    y = y_dev[idx_full]

    print(f"[VIS] Samples PCA : {len(y)}")

    print("\n[2] PCA 2D...")
    pca = pca_2d(X)
    fig, ax = plt.subplots(figsize=(10, 7))
    scatter_by_label(ax, pca, y, "PCA 2D - Final TF-IDF Configuration")
    ax.set_xlabel("Komponen 1")
    ax.set_ylabel("Komponen 2")
    savefig(fig, OUT / "pca_2d.png")

    print("\n[3] PCA 3D...")
    pca3 = reduce_svd(X, 3)
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    for label in sorted(EXPECTED_LABELS):
        mask = y == label
        ax.scatter(
            pca3[mask, 0], pca3[mask, 1], pca3[mask, 2],
            s=18, alpha=0.65, label=label.capitalize()
        )
    ax.set_title("PCA 3D - Final TF-IDF Configuration")
    ax.set_xlabel("Komponen 1")
    ax.set_ylabel("Komponen 2")
    ax.set_zlabel("Komponen 3")
    ax.legend(title="Sentimen")
    savefig(fig, OUT / "pca_3d.png")

    print("\n[4] t-SNE 2D...")
    tsne_n = min(N_TSNE, len(y_dev))
    idx_tsne = rng.choice(len(y_dev), size=tsne_n, replace=False)
    X_tsne = X_dev[idx_tsne]
    y_tsne = y_dev[idx_tsne]
    tsne, perplexity = tsne_2d(X_tsne)

    fig, ax = plt.subplots(figsize=(10, 7))
    scatter_by_label(
        ax, tsne, y_tsne,
        f"t-SNE 2D - Final TF-IDF Configuration (perplexity={perplexity})"
    )
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    savefig(fig, OUT / "tsne_2d.png")

    print("\n[5] PCA vs t-SNE...")
    pca_cmp = pca_2d(X_tsne)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    scatter_by_label(axes[0], pca_cmp, y_tsne, "PCA 2D")
    scatter_by_label(
        axes[1], tsne, y_tsne,
        f"t-SNE 2D (perplexity={perplexity})"
    )
    axes[0].set_xlabel("Komponen 1")
    axes[0].set_ylabel("Komponen 2")
    axes[1].set_xlabel("t-SNE 1")
    axes[1].set_ylabel("t-SNE 2")
    fig.suptitle("PCA vs t-SNE - Final TF-IDF Configuration")
    fig.tight_layout()
    savefig(fig, OUT / "pca_vs_tsne.png")

    report = {
        "canonical_rows": len(df),
        "development_rows": len(dev_df),
        "holdout_rows_excluded": len(df) - len(dev_df),
        "visualization_sample": full_n,
        "tsne_sample": tsne_n,
        "random_state": RANDOM_STATE,
        "tfidf_parameters": {
            "max_features": 1000,
            "ngram_range": [1, 1],
            "sublinear_tf": False,
            "min_df": 2,
            "max_df": 0.9,
        },
        "training_svm_performed": False,
        "model_selection_performed": False,
        "note": "PCA/t-SNE adalah visualisasi eksploratif; tidak digunakan untuk memilih model.",
    }
    (OUT / "visualization_test_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 82)
    print("[PASS] 4 visualisasi berhasil dibuat.")
    print(f"[OUTPUT] {OUT}")
    print("[INFO] Tidak ada training SVM dan tidak ada perubahan model final.")
    print("=" * 82)


if __name__ == "__main__":
    main()
