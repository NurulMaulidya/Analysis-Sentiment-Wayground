"""
Train Final Model - Wayground Sentiment Analysis
================================================

CANONICAL training entry point for the final model.

This script is the single source of truth for producing the inference
artifact used by the website:

    models/final/final_pipeline.joblib   (TF-IDF + OneVsOneClassifier + Linear SVM)
    models/final/metadata.json
    output/experiments/final_model_evaluation.json
    output/experiments/final_classification_report.json
    output/experiments/final_confusion_matrix.csv
    output/experiments/final_holdout_predictions.csv

Design rules (see metodologi_final.md):
  * Configuration comes from ``shared/final_config.py`` (single source of truth)
    and is cross-checked against ``output/experiments/best_config.json``.
  * The holdout is used for the FINAL evaluation ONLY. It is never used to
    select hyper-parameters. Selection was done by cross-validation on the
    development set (Experiment 3 and 4).
  * The model is trained on the DEVELOPMENT split only, so the deployed
    artifact is exactly the artifact that was evaluated on the holdout.
  * TF-IDF is fitted inside the Pipeline, therefore only on the training fold.

Run from the project root:
    python scripts/train_final_model.py
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsOneClassifier
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.final_config import (  # noqa: E402
    DATASET_RELATIVE_PATH,
    EXPECTED_CLASS_DISTRIBUTION,
    EXPECTED_DATASET_ROWS,
    FINAL_CLASSIFICATION_REPORT_PATH,
    FINAL_CONFUSION_MATRIX_PATH,
    FINAL_EVALUATION_PATH,
    FINAL_METADATA_PATH,
    FINAL_MODEL_CONFIG,
    FINAL_PIPELINE_PATH,
    FINAL_PREDICTIONS_PATH,
    LABEL_COLUMN,
    RANDOM_STATE,
    STRATIFY,
    TEST_SIZE,
    TEXT_COLUMN,
    TRAIN_TEST_SPLIT_RATIO,
)
from scripts.final_config import (
    verify_best_config_agrees as verify_shared_best_config_agrees,
)
from scripts import final_config  # noqa: E402
from shared.preprocessing import LEGACY_VERSION, PREPROCESSING_VERSION, preprocess_text  # noqa: E402

BEST_CONFIG_PATH = PROJECT_ROOT / "output" / "experiments" / "best_config.json"
DATASET_PATH = PROJECT_ROOT / DATASET_RELATIVE_PATH
EXPECTED_CLASSES = ["negatif", "netral", "positif"]

# Canonical mapping of the three label spellings that may appear in a file.
LABEL_ALIASES = {"positive": "positif", "neutral": "netral", "negative": "negatif"}


# =============================================================================
# HELPERS
# =============================================================================

def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")
    with path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Format JSON tidak valid: {path}")
    return data


def _read_dataset(path: Path) -> pd.DataFrame:
    """Read the canonical dataset, tolerating the delimiters used by the pipeline."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset canonical tidak ditemukan: {path}")
    required = {TEXT_COLUMN, LABEL_COLUMN}
    last_error: Exception | None = None
    for delimiter in (",", ";", "\t"):
        try:
            candidate = pd.read_csv(
                path, sep=delimiter, encoding="utf-8-sig", engine="python", keep_default_na=False,
                dtype={"reviewId": str, "content": str, TEXT_COLUMN: str},
            )
        except Exception as exc:  # pragma: no cover - defensive
            last_error = exc
            continue
        if required.issubset(candidate.columns):
            return candidate
    details = f" Kolom yang dicari: {sorted(required)}."
    if last_error:
        details += f" Error terakhir: {last_error}"
    raise ValueError(f"Gagal membaca dataset dengan delimiter yang didukung.{details}")


def _prepare_dataset(path: Path) -> pd.DataFrame:
    df = _read_dataset(path)

    df[TEXT_COLUMN] = df[TEXT_COLUMN].fillna("").astype(str)
    df[LABEL_COLUMN] = (
        df[LABEL_COLUMN].fillna("").astype(str).str.strip().str.casefold()
    )
    df[LABEL_COLUMN] = df[LABEL_COLUMN].replace(LABEL_ALIASES)

    before = len(df)
    df = df.loc[df[TEXT_COLUMN].str.strip().ne("") & df[LABEL_COLUMN].ne("")].copy()
    df = df.reset_index(drop=True)
    removed = before - len(df)
    if removed:
        print(f"[WARN] Baris dengan teks/label kosong dibuang: {removed}")

    actual_classes = set(df[LABEL_COLUMN].unique())
    invalid = actual_classes - set(EXPECTED_CLASSES)
    if invalid:
        raise ValueError(
            f"Label pada {LABEL_COLUMN} tidak valid: {sorted(invalid)}. "
            f"Label yang diizinkan: {EXPECTED_CLASSES}"
        )
    if actual_classes != set(EXPECTED_CLASSES):
        raise ValueError(
            f"Dataset wajib memiliki tiga kelas {EXPECTED_CLASSES}; "
            f"ditemukan {sorted(actual_classes)}"
        )
    return df


def _distribution(labels) -> dict[str, int]:
    counts = pd.Series(labels).value_counts()
    return {label: int(counts.get(label, 0)) for label in EXPECTED_CLASSES}


def _print_distribution(title: str, labels) -> dict[str, int]:
    dist = _distribution(labels)
    print(f"\n{title}")
    for label in EXPECTED_CLASSES:
        print(f"  {label:<8}: {dist[label]}")
    return dist


# =============================================================================
# CONFIGURATION CONSISTENCY
# =============================================================================

def verify_best_config_agrees() -> None:
    """
    The locked experiment config file must agree with shared/final_config.py.

    Delegasi ke ``shared.final_config.verify_best_config_agrees`` supaya
    sumber kebenaran hanya satu dan validasi tidak terduplikasi.
    """
    verify_shared_best_config_agrees()
    print("[OK] best_config.json agrees with shared/final_config.py")


# =============================================================================
# MODEL BUILDERS
# =============================================================================

def build_vectorizer() -> TfidfVectorizer:
    cfg = FINAL_MODEL_CONFIG["tfidf"]
    return TfidfVectorizer(
        max_features=int(cfg["max_features"]),
        ngram_range=tuple(int(x) for x in cfg["ngram_range"]),
        sublinear_tf=bool(cfg["sublinear_tf"]),
        min_df=int(cfg["min_df"]),
        max_df=float(cfg["max_df"]),
    )


def build_classifier():
    """Classifier honouring the locked multiclass strategy (OVO)."""
    cfg = FINAL_MODEL_CONFIG["svm"]
    strategy = FINAL_MODEL_CONFIG["multiclass"]["strategy"]
    base_svm = SVC(
        kernel=str(cfg["kernel"]),
        C=float(cfg["C"]),
        gamma=cfg.get("gamma", "scale"),
        class_weight=cfg.get("class_weight"),
        random_state=RANDOM_STATE,
    )
    if strategy == "ovo":
        return OneVsOneClassifier(base_svm)
    if strategy == "ovr":
        from sklearn.multiclass import OneVsRestClassifier

        return OneVsRestClassifier(base_svm)
    raise ValueError(
        f"Strategi multiclass tidak dikenal: {strategy!r}. "
        "Hanya 'ovo' dan 'ovr' yang didukung."
    )


# =============================================================================
# MAIN
# =============================================================================

def saved_final_evaluation(identity):
    artifacts = (FINAL_PIPELINE_PATH, FINAL_METADATA_PATH, FINAL_EVALUATION_PATH, FINAL_PREDICTIONS_PATH,
                 FINAL_CLASSIFICATION_REPORT_PATH, FINAL_CONFUSION_MATRIX_PATH)
    if not all(path.is_file() for path in artifacts):
        return None
    try:
        metadata = load_json(FINAL_METADATA_PATH)
        evaluation = load_json(FINAL_EVALUATION_PATH)
    except (OSError, ValueError):
        return None
    if not final_config.matches_training_identity(metadata, identity):
        return None
    if not final_config.matches_training_identity(evaluation, identity, "configuration"):
        return None
    metrics = evaluation.get("holdout_metrics")
    return evaluation if isinstance(metrics, dict) and "f1_macro" in metrics else None


def save_evaluation_with_error_rates(evaluation: dict[str, Any]) -> None:
    """Turunkan tingkat kesalahan dari confusion matrix holdout yang sudah dihitung."""
    labels = evaluation["confusion_matrix_labels"]
    matrix = np.asarray(evaluation["confusion_matrix"])
    if (matrix.shape != (len(labels), len(labels)) or not np.issubdtype(matrix.dtype, np.integer)
            or (matrix < 0).any() or len(set(labels)) != len(labels)):
        raise ValueError("Confusion matrix evaluasi tidak valid.")

    support = matrix.sum(axis=1)
    errors = support - matrix.diagonal()
    total = int(support.sum())
    wrong = int(errors.sum())
    holdout = evaluation["holdout_metrics"]
    if not total or not np.isclose((total - wrong) / total, holdout["accuracy"], rtol=0, atol=1e-10):
        raise ValueError("Confusion matrix dan akurasi holdout tidak konsisten.")

    for label, class_support in zip(labels, support):
        if evaluation["per_class"][label]["support"] != class_support:
            raise ValueError(f"Jumlah ulasan kelas {label} berbeda dari confusion matrix.")

    holdout.update(error_rate=wrong / total, misclassified=wrong)
    evaluation["metrics"]["holdout_error_rate"] = holdout["error_rate"]
    for label, class_support, class_errors in zip(labels, support, errors):
        evaluation["per_class"][label].update(
            error_rate=int(class_errors) / int(class_support) if class_support else None,
            misclassified=int(class_errors),
        )

    payload = json.dumps(evaluation, indent=2, ensure_ascii=False)
    if FINAL_EVALUATION_PATH.is_file() and FINAL_EVALUATION_PATH.read_text(encoding="utf-8-sig") == payload:
        return
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=FINAL_EVALUATION_PATH.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(FINAL_EVALUATION_PATH)
    finally:
        temporary.unlink(missing_ok=True)


def print_holdout_error_rates(evaluation: dict[str, Any]) -> None:
    print("\nHOLDOUT ERROR RATE")
    holdout = evaluation["holdout_metrics"]
    total = sum(row["support"] for row in evaluation["per_class"].values())
    print(f"  Keseluruhan     : {holdout['error_rate']:.2%} ({holdout['misclassified']}/{int(total)} salah)")
    for label, row in evaluation["per_class"].items():
        rate = f"{row['error_rate']:.2%}" if row["error_rate"] is not None else "tidak tersedia"
        print(f"  {label.capitalize():<15} : {rate} ({row['misclassified']}/{int(row['support'])} salah)")


def build_final_pipeline():
    from scripts.experiments.common import build_resampling_pipeline

    method = FINAL_MODEL_CONFIG["imbalance"]["method"]
    return build_resampling_pipeline(build_vectorizer(), build_classifier(), method)


def main(*, force=False) -> None:
    print("=" * 80)
    print("FINAL MODEL TRAINING - WAYGROUND SENTIMENT ANALYSIS")
    print("=" * 80)

    print("\n[1/8] LOADING FINAL CONFIGURATION")
    print(f"Source of truth : shared/final_config.py")
    print(f"Cross-check     : {BEST_CONFIG_PATH.relative_to(PROJECT_ROOT)}")
    verify_best_config_agrees()
    final_config.validate_config(require_dataset=False)
    print("[OK] Final configuration validated.")

    tfidf_cfg = FINAL_MODEL_CONFIG["tfidf"]
    svm_cfg = FINAL_MODEL_CONFIG["svm"]
    print("\n[FINAL CONFIGURATION]")
    print(
        f"  Split             : "
        f"{int(TRAIN_TEST_SPLIT_RATIO * 100)}:{int(TEST_SIZE * 100)}"
    )
    print(f"  Random State      : {RANDOM_STATE}")
    print(f"  Stratify          : {STRATIFY}")
    print(f"  TF-IDF Features   : {tfidf_cfg['max_features']}")
    print(f"  TF-IDF N-gram     : {tuple(tfidf_cfg['ngram_range'])}")
    print(f"  Sublinear TF      : {tfidf_cfg['sublinear_tf']}")
    print(f"  min_df / max_df   : {tfidf_cfg['min_df']} / {tfidf_cfg['max_df']}")
    print(f"  SVM               : kernel={svm_cfg['kernel']}, C={svm_cfg['C']}")
    print(f"  Class Weight      : {svm_cfg['class_weight']}")
    print(f"  Imbalance         : {FINAL_MODEL_CONFIG['imbalance']['method']}")
    print(f"  Multiclass        : {FINAL_MODEL_CONFIG['multiclass']['strategy'].upper()}")

    print("\n[2/8] LOADING CANONICAL DATASET")
    print(f"Dataset: {DATASET_PATH.relative_to(PROJECT_ROOT)}")
    df = _prepare_dataset(DATASET_PATH)
    versions = set(df["preprocessing_version"].fillna("")) if "preprocessing_version" in df else {LEGACY_VERSION}
    if len(versions) != 1 or not versions.issubset({LEGACY_VERSION, PREPROCESSING_VERSION}):
        raise ValueError("Dataset training harus memiliki tepat satu versi preprocessing yang dikenal.")
    preprocessing_profile = versions.pop()
    from pipeline.run_pipeline import STAGE5_DEV, STAGE5_HOLDOUT, sha256, stage5_split

    identity = {"dataset_sha256": sha256(DATASET_PATH), "config_sha256": final_config.model_configuration_sha256()}
    if preprocessing_profile == PREPROCESSING_VERSION:
        from pipeline.labeling import LABELING_SIGNATURE_COLUMN, labeling_signature

        reproduced = df["content"].map(preprocess_text)
        if not reproduced.eq(df[TEXT_COLUMN]).all():
            raise ValueError("processed_text training tidak cocok dengan preprocessing yang aktif.")
        signature = labeling_signature()
        if LABELING_SIGNATURE_COLUMN not in df or not df[LABELING_SIGNATURE_COLUMN].eq(signature).all():
            raise ValueError("Dataset training belum dilabeli dengan kamus aktif.")
        if df[TEXT_COLUMN].duplicated().any():
            raise ValueError("Dataset Stage 3 memiliki duplikat teks preprocessing. Jalankan cleaning Stage 2.")
    print(f"Rows       : {len(df)}")
    print(f"Text       : {TEXT_COLUMN}")
    print(f"Label      : {LABEL_COLUMN}")
    full_dist = _print_distribution("Full distribution:", df[LABEL_COLUMN])

    if preprocessing_profile == LEGACY_VERSION and len(df) != EXPECTED_DATASET_ROWS:
        raise ValueError(
            "Jumlah data tidak sesuai dengan dataset eksperimen yang dikunci. "
            f"Expected {EXPECTED_DATASET_ROWS}, actual {len(df)}."
        )
    if preprocessing_profile == LEGACY_VERSION and full_dist != EXPECTED_CLASS_DISTRIBUTION:
        raise ValueError(
            "Distribusi sentiment_label_final tidak sesuai dengan dataset "
            "eksperimen yang dikunci.\n"
            f"Expected: {EXPECTED_CLASS_DISTRIBUTION}\nActual:   {full_dist}"
        )
    print("[OK] Canonical dataset and label distribution validated.")

    print("\n[3/8] CREATING FIXED DEVELOPMENT / HOLDOUT SPLIT")
    if preprocessing_profile == PREPROCESSING_VERSION:
        development, holdout = stage5_split(False)
        train_idx = development["dataset_index"].to_numpy(dtype=int)
        holdout_idx = holdout["dataset_index"].to_numpy(dtype=int)
        if sorted(np.concatenate([train_idx, holdout_idx]).tolist()) != list(range(len(df))):
            raise ValueError("Indeks split Stage 5 tidak mencakup dataset canonical secara tepat.")
        for partition, indices in ((development, train_idx), (holdout, holdout_idx)):
            for column in ("reviewId", TEXT_COLUMN, LABEL_COLUMN):
                expected = df.iloc[indices][column].astype(str)
                observed = partition[column].astype(str)
                if column == LABEL_COLUMN:
                    observed = observed.str.casefold()
                if observed.tolist() != expected.tolist():
                    raise ValueError(f"Split Stage 5 berbeda dari dataset canonical pada kolom {column}.")
        identity.update(development_sha256=sha256(STAGE5_DEV), holdout_sha256=sha256(STAGE5_HOLDOUT))
    else:
        train_idx, holdout_idx = train_test_split(
            np.arange(len(df)), test_size=TEST_SIZE, random_state=RANDOM_STATE,
            stratify=df[LABEL_COLUMN].to_numpy() if STRATIFY else None,
        )
    dev_df = df.iloc[train_idx].copy()
    holdout_df = df.iloc[holdout_idx].copy()
    X_dev = dev_df[TEXT_COLUMN].to_numpy()
    y_dev = dev_df[LABEL_COLUMN].to_numpy()
    X_holdout = holdout_df[TEXT_COLUMN].to_numpy()
    y_holdout = holdout_df[LABEL_COLUMN].to_numpy()
    print(f"Development : {len(X_dev)}")
    print(f"Holdout     : {len(X_holdout)}")
    if len(train_idx) + len(holdout_idx) != len(df) or set(train_idx) & set(holdout_idx):
        raise RuntimeError(
            "Validasi split gagal: terdapat kehilangan atau tumpang tindih indeks."
        )
    _print_distribution("Development distribution:", y_dev)
    _print_distribution("Holdout distribution:", y_holdout)

    saved = saved_final_evaluation(identity) if not force else None
    if saved is not None:
        save_evaluation_with_error_rates(saved)
        print("\n[OK] Konfigurasi, split, dan evaluasi final cocok dengan artefak tersimpan.")
        print(f"Macro F1 holdout tersimpan: {saved['holdout_metrics']['f1_macro']:.4f}")
        print_holdout_error_rates(saved)
        print(f"Model: {FINAL_PIPELINE_PATH}")
        print(f"Evaluasi: {FINAL_EVALUATION_PATH}")
        return

    print("\n[4/8] BUILDING FINAL PIPELINE")
    final_pipeline = build_final_pipeline()
    final_pipeline.wayground_preprocessing_version_ = preprocessing_profile
    final_pipeline.wayground_dataset_sha256_ = identity["dataset_sha256"]
    final_pipeline.wayground_training_identity_ = identity.copy()
    print("[PIPELINE] " + " -> ".join(final_pipeline.named_steps))

    print("\n[5/8] TRAINING FINAL MODEL")
    print("Training data : DEVELOPMENT ONLY")
    print(f"Training rows : {len(X_dev)}")
    print("Holdout       : NOT USED FOR TRAINING")
    final_pipeline.fit(X_dev, y_dev)
    print("[OK] Final model trained.")

    print("\n[6/8] FINAL HOLDOUT EVALUATION")
    print("WARNING: holdout is evaluated once and must not be used for tuning.")
    y_holdout_pred = final_pipeline.predict(X_holdout)
    accuracy = accuracy_score(y_holdout, y_holdout_pred)
    precision = precision_score(
        y_holdout, y_holdout_pred, labels=EXPECTED_CLASSES, average="macro", zero_division=0
    )
    recall = recall_score(
        y_holdout, y_holdout_pred, labels=EXPECTED_CLASSES, average="macro", zero_division=0
    )
    macro_f1 = f1_score(
        y_holdout, y_holdout_pred, labels=EXPECTED_CLASSES, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(
        y_holdout, y_holdout_pred, labels=EXPECTED_CLASSES, average="weighted", zero_division=0
    )
    y_dev_pred = final_pipeline.predict(X_dev)
    train_accuracy = accuracy_score(y_dev, y_dev_pred)
    train_macro_f1 = f1_score(
        y_dev, y_dev_pred, labels=EXPECTED_CLASSES, average="macro", zero_division=0
    )
    print("\nFINAL HOLDOUT METRICS")
    print(f"  Accuracy        : {accuracy:.4f}")
    print(f"  Precision Macro : {precision:.4f}")
    print(f"  Recall Macro    : {recall:.4f}")
    print(f"  Macro F1        : {macro_f1:.4f}")
    print(f"  Weighted F1     : {weighted_f1:.4f}")
    print("\nTRAINING DIAGNOSTIC")
    print(f"  Train Accuracy  : {train_accuracy:.4f}")
    print(f"  Train Macro F1  : {train_macro_f1:.4f}")

    print("\n[7/8] CLASSIFICATION REPORT AND CONFUSION MATRIX")
    report = classification_report(
        y_holdout, y_holdout_pred, labels=EXPECTED_CLASSES, target_names=EXPECTED_CLASSES,
        output_dict=True, zero_division=0,
    )
    print(classification_report(
        y_holdout, y_holdout_pred, labels=EXPECTED_CLASSES, target_names=EXPECTED_CLASSES,
        zero_division=0,
    ))
    cm = confusion_matrix(y_holdout, y_holdout_pred, labels=EXPECTED_CLASSES)
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual_{label}" for label in EXPECTED_CLASSES],
        columns=[f"Predicted_{label}" for label in EXPECTED_CLASSES],
    )
    print("CONFUSION MATRIX")
    print(cm_df.to_string())
    if int(cm.sum()) != len(X_holdout):
        raise RuntimeError(
            f"Confusion matrix total {int(cm.sum())} != jumlah sampel holdout {len(X_holdout)}"
        )

    print("\n[8/8] SAVING FINAL ARTIFACTS")
    FINAL_PIPELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    FINAL_EVALUATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().isoformat()
    model_version = datetime.now().strftime("%Y%m%d_%H%M%S")

    joblib.dump(final_pipeline, FINAL_PIPELINE_PATH)
    cm_df.to_csv(FINAL_CONFUSION_MATRIX_PATH, encoding="utf-8-sig")
    with FINAL_CLASSIFICATION_REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    pred_df = pd.DataFrame({
        "dataset_index": holdout_df.index.to_numpy(),
        "actual_sentiment": y_holdout,
        "predicted_sentiment": y_holdout_pred,
        "correct": y_holdout == y_holdout_pred,
        "processed_text": X_holdout,
    })
    for optional_col in ("reviewId", "content", "rating", "at", "tanggal", "label_source"):
        if optional_col in holdout_df.columns:
            pred_df.insert(1, optional_col, holdout_df[optional_col].to_numpy())
    pred_df.to_csv(FINAL_PREDICTIONS_PATH, index=False, encoding="utf-8-sig")

    expert_metrics = None
    if "label_source" in pred_df:
        expert = pred_df.loc[pred_df["label_source"].eq("Expert")]
        if not expert.empty:
            expert_metrics = {
                "rows": len(expert),
                "accuracy": float(expert["correct"].mean()),
                "f1_macro": float(f1_score(expert["actual_sentiment"], expert["predicted_sentiment"],
                                           labels=EXPECTED_CLASSES, average="macro", zero_division=0)),
                "support": _distribution(expert["actual_sentiment"]),
            }

    dataset_info = {
        "path": str(DATASET_PATH.relative_to(PROJECT_ROOT)),
        "sha256": identity["dataset_sha256"],
        "labeling_signature": signature if preprocessing_profile == PREPROCESSING_VERSION else None,
        "neutral_threshold": final_config.NEUTRAL_THRESHOLD if preprocessing_profile == PREPROCESSING_VERSION else None,
        "total_samples": int(len(df)),
        "development_samples": int(len(X_dev)),
        "holdout_samples": int(len(X_holdout)),
        "text_column": TEXT_COLUMN,
        "label_column": LABEL_COLUMN,
        "class_distribution": full_dist,
        "classes": EXPECTED_CLASSES,
    }
    split_info = {
        "train_size": TRAIN_TEST_SPLIT_RATIO,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "stratify": STRATIFY,
    }
    metrics = {
        "holdout_accuracy": float(accuracy),
        "holdout_precision_macro": float(precision),
        "holdout_recall_macro": float(recall),
        "holdout_f1_macro": float(macro_f1),
        "holdout_f1_weighted": float(weighted_f1),
        "train_accuracy_diagnostic": float(train_accuracy),
        "train_f1_macro_diagnostic": float(train_macro_f1),
    }
    artifacts = {
        "pipeline": str(FINAL_PIPELINE_PATH.relative_to(PROJECT_ROOT)),
        "model": str(FINAL_PIPELINE_PATH.relative_to(PROJECT_ROOT)),
        "vectorizer": str(FINAL_PIPELINE_PATH.relative_to(PROJECT_ROOT)),
        "metadata": str(FINAL_METADATA_PATH.relative_to(PROJECT_ROOT)),
        "predictions": str(FINAL_PREDICTIONS_PATH.relative_to(PROJECT_ROOT)),
        "evaluation": str(FINAL_EVALUATION_PATH.relative_to(PROJECT_ROOT)),
        "classification_report": str(FINAL_CLASSIFICATION_REPORT_PATH.relative_to(PROJECT_ROOT)),
        "confusion_matrix": str(FINAL_CONFUSION_MATRIX_PATH.relative_to(PROJECT_ROOT)),
    }
    versions = {
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }

    evaluation = {
        "status": "final",
        "identity": identity,
        "model_version": model_version,
        "evaluation_timestamp": timestamp,
        "methodology": {
            "selection_metric": "f1_macro",
            "holdout_used_for_selection": False,
            "holdout_evaluated_once": True,
            "final_evaluation_set": "untouched_holdout",
            "training_data": "development_only",
            "configuration_policy": "reuse_locked_research_configuration",
        },
        "dataset": dataset_info,
        "split": split_info,
        "configuration": FINAL_MODEL_CONFIG,
        "metrics": metrics,
        "holdout_metrics": {
            "accuracy": float(accuracy),
            "precision_macro": float(precision),
            "recall_macro": float(recall),
            "f1_macro": float(macro_f1),
            "f1_weighted": float(weighted_f1),
        },
        "confusion_matrix": cm.tolist(),
        "expert_holdout": expert_metrics,
        "confusion_matrix_labels": EXPECTED_CLASSES,
        "per_class": {
            cls: {
                "precision": report[cls]["precision"],
                "recall": report[cls]["recall"],
                "f1-score": report[cls]["f1-score"],
                "support": report[cls]["support"],
            }
            for cls in EXPECTED_CLASSES
        },
        "versions": versions,
        "artifacts": artifacts,
    }
    save_evaluation_with_error_rates(evaluation)
    print_holdout_error_rates(evaluation)

    metadata = {
        "status": "FINAL",
        "identity": identity,
        "model_version": model_version,
        "preprocessing_version": preprocessing_profile,
        "training_timestamp": timestamp,
        "config_source": "shared/final_config.py",
        "experiment_config": str(BEST_CONFIG_PATH.relative_to(PROJECT_ROOT)),
        "dataset_source": str(DATASET_PATH.relative_to(PROJECT_ROOT)),

        # Holdout governance
        "holdout_used_for_selection": False,
        "holdout_evaluated_once": True,

        "dataset": dataset_info,
        "split": split_info,
        "model": FINAL_MODEL_CONFIG,

        "evaluation": {
            "selection_metric": "f1_macro",
            "holdout_used_for_selection": False,
            "holdout_evaluated_once": True,
            "accuracy": float(accuracy),
            "precision_macro": float(precision),
            "recall_macro": float(recall),
            "f1_macro": float(macro_f1),
            "f1_weighted": float(weighted_f1),
            "train_accuracy_diagnostic": float(train_accuracy),
            "train_f1_macro_diagnostic": float(train_macro_f1),
        },
        "versions": versions,
        "artifacts": artifacts,
        "canonical_inference_artifact": str(FINAL_PIPELINE_PATH.relative_to(PROJECT_ROOT)),
    }
    with FINAL_METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("\n[FILES SAVED]")
    for name, path in (
        ("Pipeline", FINAL_PIPELINE_PATH),
        ("Metadata", FINAL_METADATA_PATH),
        ("Evaluation", FINAL_EVALUATION_PATH),
        ("Classification Report", FINAL_CLASSIFICATION_REPORT_PATH),
        ("Confusion Matrix", FINAL_CONFUSION_MATRIX_PATH),
        ("Holdout Predictions", FINAL_PREDICTIONS_PATH),
    ):
        print(f"  {name:<20}: {path}")
    print("\n" + "=" * 80)
    print("FINAL MODEL TRAINING COMPLETE")
    print("=" * 80)
    print("\nFINAL RESULT")
    print(f"  Accuracy        : {accuracy:.4f}")
    print(f"  Precision Macro : {precision:.4f}")
    print(f"  Recall Macro    : {recall:.4f}")
    print(f"  Macro F1        : {macro_f1:.4f}")
    print("\n[IMPORTANT]")
    print(f"  Holdout {len(X_holdout)} data dievaluasi satu kali.")
    print("  Jangan gunakan holdout untuk tuning atau pemilihan model lagi.")
    print(f"  Artifact inference canonical: {FINAL_PIPELINE_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Latih model dari konfigurasi final yang terkunci.")
    parser.add_argument("--force", action="store_true", help="Bangun ulang artefak model dan evaluasi final.")
    main(force=parser.parse_args().force)
