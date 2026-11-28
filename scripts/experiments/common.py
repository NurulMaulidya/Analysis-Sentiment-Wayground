"""
Common utilities untuk Experiment 1-6.

Tujuan:
- Menyatukan path dataset canonical.
- Menyatukan validasi dataset.
- Menyatukan deteksi kolom.
- Menyatukan normalisasi label.
- Menyatukan fixed split 80:20.
- Menyatukan utilitas output JSON dan distribusi label.
- Menghindari duplikasi kode antar eksperimen.

Catatan metodologis:
- Dataset canonical adalah stage3_final_labeled.csv.
- Split final ditetapkan 80:20 dengan random_state=42 dan stratifikasi.
- Data holdout 20% tidak digunakan untuk pemilihan konfigurasi eksperimen.
- Konfigurasi TF-IDF/SVM final tidak disimpan di file ini.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from functools import lru_cache
import os
from typing import Iterable

import pandas as pd
from sklearn.model_selection import train_test_split
from shared.final_config import CV_FOLDS, RANDOM_STATE
from shared.review_split import shared_review_ids


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "pipeline_output"
    / "stage3_final_labeled.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "output" / "experiments"
EXPERIMENT_OUTPUT_DIR = Path(os.environ.get("WAYGROUND_EXPERIMENT_OUTPUT_DIR", str(OUTPUT_DIR / "candidates")))


# ============================================================
# FIXED METHODOLOGY
# ============================================================

FINAL_TRAIN_RATIO = 0.80
FINAL_TEST_RATIO = 0.20

TEXT_COLUMN_CANDIDATES = (
    "processed_text",
    "preprocessed_text",
    "clean_text",
    "content",
    "review",
    "text",
)

LABEL_COLUMN_CANDIDATES = (
    "sentiment_label_final",
    "label",
    "sentiment",
    "sentiment_normalized",
)

VALID_LABELS = (
    "positif",
    "netral",
    "negatif",
)


# ============================================================
# HEADER
# ============================================================

def print_header(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# COLUMN DETECTION
# ============================================================

def detect_column(
    df: pd.DataFrame,
    candidates: Iterable[str],
    column_type: str,
) -> str:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "detect_column() membutuhkan pandas.DataFrame, "
            f"tetapi menerima {type(df).__name__}."
        )

    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        f"Kolom {column_type} tidak ditemukan.\n"
        f"Kandidat: {list(candidates)}\n"
        f"Kolom tersedia: {list(df.columns)}"
    )


def detect_text_column(df: pd.DataFrame) -> str:
    return detect_column(
        df,
        TEXT_COLUMN_CANDIDATES,
        "teks",
    )


def detect_label_column(df: pd.DataFrame) -> str:
    return detect_column(
        df,
        LABEL_COLUMN_CANDIDATES,
        "label sentimen",
    )


# ============================================================
# LABEL NORMALIZATION
# ============================================================

def normalize_label(value) -> str | None:
    if value is None or pd.isna(value):
        return None

    value = str(value).strip().lower()

    mapping = {
        "positif": "positif",
        "positive": "positif",
        "pos": "positif",

        "netral": "netral",
        "neutral": "netral",
        "neu": "netral",

        "negatif": "negatif",
        "negative": "negatif",
        "neg": "negatif",
    }

    return mapping.get(value)


def normalize_labels(series: pd.Series) -> pd.Series:
    return series.map(normalize_label)


# ============================================================
# DATASET LOADING
# ============================================================

def load_dataset(
    data_path: str | Path | None = None,
) -> tuple[pd.DataFrame, Path]:
    """
    Membaca dataset dan mengembalikan DataFrame serta path aktual.

    sep=None + engine='python' dipertahankan karena dataset
    pipeline saat ini perlu autodetection delimiter.
    """

    if data_path is None:
        path = DATASET_PATH
    else:
        path = Path(data_path)

        if not path.is_absolute():
            path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan:\n{path}"
        )

    try:
        df = pd.read_csv(
            path,
            sep=None,
            engine="python",
        )
    except Exception as exc:
        raise RuntimeError(
            f"Gagal membaca dataset:\n{path}\n"
            f"Error: {exc}"
        ) from exc

    if df.empty:
        raise ValueError(
            f"Dataset kosong:\n{path}"
        )

    return df, path


# ============================================================
# DATASET VALIDATION
# ============================================================

def prepare_dataset(
    df: pd.DataFrame,
    text_column: str | None = None,
    label_column: str | None = None,
    normalize_label_values: bool = True,
) -> tuple[pd.DataFrame, str, str]:
    """
    Membersihkan dan memvalidasi dataset untuk eksperimen.

    Fungsi tidak melakukan:
    - deduplikasi,
    - balancing,
    - oversampling,
    - undersampling,
    - perubahan threshold,
    - feature extraction.

    Hal-hal tersebut harus dilakukan pada tahap eksperimen
    masing-masing agar metodologi tetap dapat dilacak.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "prepare_dataset() membutuhkan pandas.DataFrame, "
            f"tetapi menerima {type(df).__name__}."
        )

    df = df.copy()

    if text_column is None:
        text_column = detect_text_column(df)

    if label_column is None:
        label_column = detect_label_column(df)

    if text_column not in df.columns:
        raise ValueError(
            f"Kolom teks '{text_column}' tidak ditemukan."
        )

    if label_column not in df.columns:
        raise ValueError(
            f"Kolom label '{label_column}' tidak ditemukan."
        )

    df[text_column] = (
        df[text_column]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    if normalize_label_values:
        df[label_column] = normalize_labels(
            df[label_column]
        )
    else:
        df[label_column] = (
            df[label_column]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    df = df[
        (df[text_column] != "")
        & df[label_column].isin(VALID_LABELS)
    ].copy()

    if df.empty:
        raise ValueError(
            "Tidak ada data valid setelah validasi dataset."
        )

    class_counts = df[label_column].value_counts()

    missing_classes = [
        label
        for label in VALID_LABELS
        if label not in class_counts.index
    ]

    if missing_classes:
        raise ValueError(
            "Dataset tidak memiliki seluruh kelas sentimen. "
            f"Kelas yang hilang: {missing_classes}"
        )

    if class_counts.min() < CV_FOLDS:
        raise ValueError(
            f"Kelas terkecil hanya memiliki "
            f"{class_counts.min()} data, sedangkan "
            f"CV membutuhkan minimal {CV_FOLDS} data per kelas."
        )

    return df, text_column, label_column


# ============================================================
# CANONICAL DATASET
# ============================================================

@lru_cache(maxsize=4)
def _canonical_experiment_inputs(dataset_path: Path = DATASET_PATH, split_dir: Path | None = None):
    from pipeline.labeling import labeling_signature
    from pipeline.run_pipeline import STAGE5_DEV, STAGE5_HOLDOUT, read_auto, sha256, stage5_split

    dataset_hash = sha256(dataset_path)
    df = read_auto(dataset_path, keep_default_na=False)
    signature = labeling_signature()
    if "labeling_signature" not in df or not df["labeling_signature"].eq(signature).all():
        raise ValueError("Dataset eksperimen belum sesuai kamus aktif. Jalankan pipeline Stage 3.")
    if df["processed_text"].str.strip().eq("").any() or df["processed_text"].str.strip().duplicated().any():
        raise ValueError("Dataset eksperimen memiliki teks kosong atau duplikat setelah cleaning.")
    df["sentiment_label_final"] = normalize_labels(df["sentiment_label_final"])
    if set(df["sentiment_label_final"]) != set(VALID_LABELS):
        raise ValueError("Dataset eksperimen harus memiliki tiga kelas sentimen yang valid.")

    if split_dir is None:
        if dataset_path != DATASET_PATH and dataset_hash != sha256(DATASET_PATH):
            raise ValueError("Gunakan --split-dir untuk dataset lain agar holdout yang ditetapkan tetap terlindungi.")
        development, holdout = stage5_split(False)
        development_path, holdout_path = STAGE5_DEV, STAGE5_HOLDOUT
    else:
        development_path, holdout_path = split_dir / "development.csv", split_dir / "holdout.csv"
        metadata = json.loads((split_dir / "split_metadata.json").read_text(encoding="utf-8-sig"))
        for key, digest in (
            ("dataset_sha256", dataset_hash), ("development_sha256", sha256(development_path)),
            ("holdout_sha256", sha256(holdout_path)),
        ):
            if metadata.get(key) != digest:
                raise ValueError(f"Identitas split tidak sesuai dengan metadata: {key}.")
        development = read_auto(development_path, keep_default_na=False)
        holdout = read_auto(holdout_path, keep_default_na=False)
    train_ids, holdout_ids = (part["dataset_index"].tolist() for part in (development, holdout))
    if sorted(train_ids + holdout_ids) != list(range(len(df))):
        raise ValueError("Split Stage 5 tidak mencakup dataset canonical secara tepat.")
    if shared_review_ids(df.iloc[train_ids], df.iloc[holdout_ids]):
        raise ValueError("Split eksperimen memiliki reviewId lintas partisi.")
    for part, ids in ((development, train_ids), (holdout, holdout_ids)):
        if (part["processed_text"].tolist() != df.iloc[ids]["processed_text"].tolist()
            or normalize_labels(part["sentiment_label_final"]).tolist() != df.iloc[ids]["sentiment_label_final"].tolist()):
            raise ValueError("Teks atau label split Stage 5 berbeda dari dataset canonical.")
    if df.iloc[train_ids]["sentiment_label_final"].value_counts().min() < CV_FOLDS:
        raise ValueError(f"Development split memerlukan minimal {CV_FOLDS} ulasan per kelas.")

    identity = {
        "dataset_sha256": dataset_hash,
        "labeling_signature": signature,
        "development_sha256": sha256(development_path),
        "holdout_sha256": sha256(holdout_path),
        "dataset_rows": len(df),
        "development_rows": len(train_ids),
        "holdout_rows": len(holdout_ids),
        "random_state": RANDOM_STATE,
        "cv_folds": CV_FOLDS,
    }
    df.attrs["experiment_split"] = (train_ids, holdout_ids)
    return df, identity


def experiment_identity() -> dict:
    return _canonical_experiment_inputs()[1].copy()


def load_development_cohort(data: Path | None = None, split_dir: Path | None = None):
    dataset_path = resolve_project_path(data) if data else DATASET_PATH
    df, identity = _canonical_experiment_inputs(dataset_path, resolve_project_path(split_dir) if split_dir else None)
    development_ids, _ = df.attrs["experiment_split"]
    return df.copy(), development_ids, identity.copy(), dataset_path


def resolve_project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_locked_experiment(lock: dict, number: int, identity: dict) -> tuple[Path, dict]:
    evidence = (lock.get("experiment_verification") or {}).get("results", {})
    artifact = evidence.get(f"experiment_{number}")
    if not artifact:
        raise ValueError(f"Artefak Eksperimen {number} belum tercatat. Jalankan python -m scripts.lock_final_config.")
    path = resolve_project_path(Path(artifact["path"]))
    if not path.is_file():
        raise FileNotFoundError(f"Artefak Eksperimen {number} yang tercatat di lock tidak ditemukan: {path}")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != artifact["sha256"]:
        raise ValueError(f"Checksum Eksperimen {number} berbeda dari lock: {path}")
    result = json.loads(content.decode("utf-8-sig"))
    if not isinstance(result, dict) or result.get("input_identity") != identity:
        raise ValueError(f"Artefak Eksperimen {number} berasal dari dataset atau split berbeda: {path}")
    return path, result


def build_resampling_pipeline(vectorizer, classifier, method):
    """Let each fit resample after TF-IDF and before classification."""
    from sklearn.pipeline import Pipeline

    if method in {"none", "class_weight_balanced"}:
        return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])

    from imblearn.over_sampling import RandomOverSampler, SMOTE
    from imblearn.pipeline import Pipeline as ResamplingPipeline
    from imblearn.under_sampling import RandomUnderSampler

    samplers = {"random_over": RandomOverSampler, "random_under": RandomUnderSampler, "smote": SMOTE}
    if method not in samplers:
        raise ValueError(f"Metode imbalance tidak didukung: {method}")
    return ResamplingPipeline([
        ("tfidf", vectorizer),
        ("sampler", samplers[method](random_state=RANDOM_STATE)),
        ("classifier", classifier),
    ])


def load_experiment_artifact(path: Path, name: str) -> dict:
    with path.open(encoding="utf-8-sig") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or data.get("input_identity") != experiment_identity():
        raise ValueError(f"{name} berasal dari dataset atau split berbeda. Jalankan ulang rangkaian dari Eksperimen 3.")
    return data


def load_canonical_dataset() -> tuple[pd.DataFrame, str, str]:
    """
    Memuat canonical dataset penelitian.

    Return:
        df, text_column, label_column
    """

    df, _ = _canonical_experiment_inputs()
    text_column, label_column = "processed_text", "sentiment_label_final"

    print()
    print("=" * 70)
    print("CANONICAL DATASET")
    print("=" * 70)
    print(f"Path       : {DATASET_PATH}")
    print(f"Rows       : {len(df)}")
    print(f"Columns    : {len(df.columns)}")
    print(f"Text       : {text_column}")
    print(f"Label      : {label_column}")

    print()
    print("Distribusi label:")
    print(df[label_column].value_counts().to_string())

    return df.copy(), text_column, label_column


# ============================================================
# FIXED 80:20 SPLIT
# ============================================================

def make_fixed_split(
    df: pd.DataFrame,
    text_column: str | None = None,
    label_column: str | None = None,
):
    """
    Membuat fixed 80:20 development/holdout split.

    Development 80%:
        Digunakan oleh eksperimen untuk cross-validation.

    Holdout 20%:
        Tidak digunakan untuk pemilihan konfigurasi model.

    random_state:
        42

    stratify:
        y
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "make_fixed_split() membutuhkan pandas.DataFrame, "
            f"tetapi menerima {type(df).__name__}."
        )

    if text_column is None:
        text_column = detect_text_column(df)

    if label_column is None:
        label_column = detect_label_column(df)

    if text_column not in df.columns:
        raise ValueError(
            f"Kolom teks '{text_column}' tidak ditemukan."
        )

    if label_column not in df.columns:
        raise ValueError(
            f"Kolom label '{label_column}' tidak ditemukan."
        )

    X = df[text_column].astype(str)
    y = df[label_column].astype(str)

    if split := df.attrs.get("experiment_split"):
        train_ids, holdout_ids = split
        return X.iloc[train_ids], X.iloc[holdout_ids], y.iloc[train_ids], y.iloc[holdout_ids]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        train_size=FINAL_TRAIN_RATIO,
        test_size=FINAL_TEST_RATIO,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print()
    print("[FIXED SPLIT]")
    print(f"Train        : {len(X_train)} ({FINAL_TRAIN_RATIO:.0%})")
    print(f"Test         : {len(X_test)} ({FINAL_TEST_RATIO:.0%})")
    print(f"Random State : {RANDOM_STATE}")
    print("Stratify     : True")

    return X_train, X_test, y_train, y_test


# ============================================================
# BACKWARD-COMPATIBLE HOLDOUT ALIAS
# ============================================================

def make_final_holdout(
    df: pd.DataFrame,
    text_column: str | None = None,
    label_column: str | None = None,
):
    """
    Alias kompatibilitas untuk fixed 80:20 split.

    Gunakan make_fixed_split() pada eksperimen baru.
    """

    return make_fixed_split(
        df,
        text_column=text_column,
        label_column=label_column,
    )


# ============================================================
# JSON UTILITIES
# ============================================================

def save_json(
    data: dict,
    output_path: str | Path,
) -> Path:
    output_path = Path(output_path)

    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )

    return output_path


# ============================================================
# DISTRIBUTION
# ============================================================

def get_distribution(
    series: pd.Series,
) -> dict:
    counts = series.value_counts()
    total = len(series)

    if total == 0:
        return {
            label: {
                "count": 0,
                "percentage": 0.0,
            }
            for label in VALID_LABELS
        }

    return {
        label: {
            "count": int(counts.get(label, 0)),
            "percentage": round(
                counts.get(label, 0) / total * 100,
                4,
            ),
        }
        for label in VALID_LABELS
    }


# ============================================================
# SELF TEST
# ============================================================

def validate_common_utilities() -> None:
    """
    Pemeriksaan dasar terhadap helper common.py.
    Tidak menjalankan eksperimen model.
    """

    if RANDOM_STATE != 42:
        raise ValueError("RANDOM_STATE harus 42.")

    if CV_FOLDS != 5:
        raise ValueError("CV_FOLDS harus 5.")

    if abs(
        FINAL_TRAIN_RATIO + FINAL_TEST_RATIO - 1.0
    ) > 1e-12:
        raise ValueError(
            "Train ratio + test ratio harus sama dengan 1.0."
        )

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Canonical dataset tidak ditemukan:\n{DATASET_PATH}"
        )

    print("COMMON UTILITIES VALID")
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Dataset      : {DATASET_PATH}")
    print(f"Random state : {RANDOM_STATE}")
    print(f"CV folds     : {CV_FOLDS}")
    print(
        f"Split        : "
        f"{FINAL_TRAIN_RATIO:.0%}/{FINAL_TEST_RATIO:.0%}"
    )


if __name__ == "__main__":
    validate_common_utilities()
