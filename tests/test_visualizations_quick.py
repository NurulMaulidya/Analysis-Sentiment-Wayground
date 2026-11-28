from __future__ import annotations
"""
Quick visualization test.
Tidak melatih SVM. Menggunakan TF-IDF final configuration pada development split.
"""
from pathlib import Path
import json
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
SAMPLE_SIZE = 600
LABELS = {"negatif", "netral", "positif"}
TFIDF_PARAMS = dict(
    max_features=1000,
    ngram_range=(1, 1),
    sublinear_tf=False,
    min_df=2,
    max_df=0.9,
)


def norm_label(x):
    s = str(x).strip().lower()
    return {
        "negative": "negatif",
        "neutral": "netral",
        "positive": "positif",
    }.get(s, s)


def load():
    df = pd.read_csv(DATA)
    if len(df) != 3060:
        raise ValueError(f"Canonical dataset harus 3060 baris, ditemukan {len(df)}")
    df = df[
        df["processed_text"].notna()
        & df["processed_text"].astype(str).str.strip().ne("")
    ].copy()
    df["label_norm"] = df["sentiment_label_final"].map(norm_label)

    if set(df["label_norm"].unique()) != LABELS:
        raise ValueError(f"Label canonical tidak valid: {sorted(df['label_norm'].unique())}")

    dev, _ = train_test_split(
        df,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df["label_norm"],
    )
    dev = dev.reset_index(drop=True)

    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
    X = vectorizer.fit_transform(dev["processed_text"].astype(str))
    y = dev["label_norm"].to_numpy()

    rng = np.random.RandomState(RANDOM_STATE)
    n = min(SAMPLE_SIZE, len(y))
    idx = rng.choice(len(y), size=n, replace=False)

    return X[idx], y[idx]


def reduce_svd(X, n=50):
    n = min(n, X.shape[0] - 1, X.shape[1] - 1)
    return TruncatedSVD(n_components=n, random_state=RANDOM_STATE).fit_transform(X)


def scatter(ax, coords, y, title):
    for label in sorted(LABELS):
        mask = y == label
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            s=22, alpha=0.70, label=label.capitalize()
        )
    ax.set_title(title)
    ax.grid(alpha=0.20)
    ax.legend(title="Sentimen")


def save(fig, path):
    if not fig.axes:
        raise RuntimeError(f"Figure kosong: {path}")
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[PASS] {path}")


def main():
    print("=" * 78)
    print("QUICK FINAL SVM VISUALIZATION TEST v2")
    print("=" * 78)

    X, y = load()
    print(f"[DATA] Samples={len(y)} | Features={X.shape[1]}")
    print(f"[DATA] Labels={sorted(set(y))}")

    # PCA
    pca = reduce_svd(X, 2)
    fig, ax = plt.subplots(figsize=(9, 6))
    scatter(ax, pca, y, "PCA 2D - Final TF-IDF Configuration")
    ax.set_xlabel("Komponen 1")
    ax.set_ylabel("Komponen 2")
    save(fig, OUT / "quick_pca_2d.png")

    # t-SNE
    reduced = reduce_svd(X, min(50, X.shape[1] - 1))
    perplexity = min(30, max(5, (len(y) - 1) // 10))
    coords = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        random_state=RANDOM_STATE,
        learning_rate="auto",
        max_iter=1000,
    ).fit_transform(reduced)

    fig, ax = plt.subplots(figsize=(9, 6))
    scatter(
        ax, coords, y,
        f"t-SNE 2D - Final TF-IDF Configuration (perplexity={perplexity})"
    )
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    save(fig, OUT / "quick_tsne_2d.png")

    # Comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    scatter(axes[0], pca, y, "PCA 2D")
    scatter(axes[1], coords, y, f"t-SNE 2D (perplexity={perplexity})")
    fig.suptitle("PCA vs t-SNE - Final TF-IDF Configuration")
    fig.tight_layout()
    save(fig, OUT / "quick_pca_vs_tsne.png")

    report = {
        "development_only": True,
        "sample": len(y),
        "features": int(X.shape[1]),
        "random_state": RANDOM_STATE,
        "tfidf_parameters": TFIDF_PARAMS,
        "svm_training": False,
    }
    (OUT / "quick_visualization_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("[PASS] 3 quick visualizations berhasil dibuat.")
    print(f"[OUTPUT] {OUT}")


if __name__ == "__main__":
    main()
