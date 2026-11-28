"""
WAYGROUND DATA PIPELINE - STAGE 1 TO STAGE 8

Alur:
1. Scraping / validasi data awal
2. Preprocessing 7 tahap, lalu cleaning teks hasilnya
3. Pelabelan dengan kamus aktif dan integrasi pakar
4. Aspect detection detail dari dataset canonical
5. Train/holdout split
6. Cross-validation konfigurasi model terkunci pada development split
7. Train final model + evaluasi holdout
8. Final aspect analysis

Catatan:
- Stage 3 tetap menghasilkan stage3_labeled.csv.
- Dataset canonical stage3_final_labeled.csv tetap menjadi sumber utama
  untuk split, model final, dan analisis aspek.
- Holdout dibuat sekali secara stratified dan disimpan.
- Stage 7 memanggil scripts/train_final_model.py sehingga konfigurasi final
  tetap mengikuti output lock_final_config.py.
- Script ini tidak mengubah best_config.json secara otomatis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd


# ============================================================================
# PROJECT
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = PROJECT_ROOT / "data" / "pipeline_output"

STAGE1 = OUT / "stage1_scraped.csv"
STAGE2 = OUT / "stage2_preprocessed_new.csv"
STAGE3 = OUT / "stage3_labeled.csv"
STAGE3_FINAL = OUT / "stage3_final_labeled.csv"
STAGE4 = OUT / "stage4_aspects.csv"

STAGE5_DIR = OUT / "stage5_split"
STAGE5_DEV = STAGE5_DIR / "development.csv"
STAGE5_HOLDOUT = STAGE5_DIR / "holdout.csv"
STAGE5_META = STAGE5_DIR / "split_metadata.json"

STAGE6_DIR = OUT / "stage6_experiments"
STAGE6_SUMMARY = STAGE6_DIR / "experiment_summary.json"

STAGE7_DIR = OUT / "stage7_final"
STAGE8_DIR = OUT / "stage8_aspect_analysis"

DEFAULT_INPUT = PROJECT_ROOT / "data" / "02_data_akhir.csv"
PREPROCESSING_EXCEL = PROJECT_ROOT / "data" / "03_preprocessing_stages.xlsx"

LABEL_COLUMN = "sentiment_label_final"

SENTIMENT_CLASSES = {"Positif", "Netral", "Negatif"}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger("wayground_pipeline")


# ============================================================================
# GENERIC HELPERS
# ============================================================================

def read_auto(path: Path, *, keep_default_na: bool = True) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")

    return pd.read_csv(
        path,
        sep=None,
        engine="python",
        encoding="utf-8-sig",
        keep_default_na=keep_default_na,
        dtype={"reviewId": str, "content": str, "processed_text": str, "appVersion": str, "matched_reviewId": str},
    )


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        path,
        index=False,
        sep=";",
        encoding="utf-8-sig",
    )


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def run_python_script(script: Path, description: str, *args: str) -> None:
    """Jalankan script project sebagai subprocess."""
    if not script.exists():
        raise FileNotFoundError(
            f"Script untuk {description} tidak ditemukan: {script}"
        )

    log.info("=" * 80)
    log.info("%s", description)
    log.info("SCRIPT: %s", script)
    log.info("=" * 80)

    result = subprocess.run(
        [sys.executable, "-X", "utf8", str(script), *args],
        cwd=str(PROJECT_ROOT),
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"{description} gagal dengan exit code {result.returncode}: {script}"
        )


def validate_final_dataset(df: pd.DataFrame) -> None:
    required = {
        "reviewId",
        "processed_text",
        LABEL_COLUMN,
    }

    missing = required - set(df.columns)

    if missing:
        raise KeyError(
            "Dataset canonical tidak lengkap. "
            f"Kolom hilang: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("Dataset canonical kosong.")

    empty_text = (
        df["processed_text"]
        .fillna("")
        .astype(str)
        .str.strip()
        .eq("")
    )

    empty_label = (
        df[LABEL_COLUMN]
        .fillna("")
        .astype(str)
        .str.strip()
        .eq("")
    )

    if empty_text.any():
        raise ValueError(
            f"Dataset canonical memiliki {int(empty_text.sum())} "
            "processed_text kosong."
        )

    if empty_label.any():
        raise ValueError(
            f"Dataset canonical memiliki {int(empty_label.sum())} "
            "label final kosong."
        )

    labels = set(
        df[LABEL_COLUMN]
        .dropna()
        .astype(str)
        .str.strip()
    )

    invalid = labels - SENTIMENT_CLASSES

    if invalid:
        raise ValueError(
            f"Label final tidak valid: {sorted(invalid)}"
        )


# ============================================================================
# STAGE 1
# ============================================================================

def stage1(input_path: Path, force: bool, output_dir: Path = OUT) -> pd.DataFrame:
    path = output_dir / STAGE1.name
    audit_path = output_dir / "stage1_seleksi.csv"
    manifest_path = output_dir / "stage1_manifest.json"
    fingerprint = {"input": str(input_path.resolve()),
                   "sha256": hashlib.sha256(input_path.read_bytes()).hexdigest()}
    if not force and all(file.exists() for file in (path, audit_path, manifest_path)):
        if json.loads(manifest_path.read_text(encoding="utf-8")) == fingerprint:
            log.info("Stage 1 memakai cache: %s", path)
            return read_auto(path, keep_default_na=False)

    df = read_auto(input_path, keep_default_na=False)

    if "content" not in df.columns:
        raise KeyError(
            "Kolom 'content' tidak ditemukan pada input scraping."
        )

    audit = df.copy()
    audit.insert(0, "source_row", range(1, len(audit) + 1))
    audit["status"] = "KEEP_STAGE1"
    save_csv(audit, audit_path)
    save_csv(df, path)
    save_json(fingerprint, manifest_path)

    log.info("STAGE 1: %d baris dari keluaran scraper", len(df))
    return df


# ============================================================================
# STAGE 2
# ============================================================================

def stage2(df: pd.DataFrame, force: bool, output_dir: Path = OUT) -> pd.DataFrame:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from pipeline import clean_data
    from shared import preprocessing

    path = output_dir / STAGE2.name
    preprocessed_path = output_dir / "stage2_preprocessed_all.csv"
    audit_path = output_dir / preprocessing.PREPROCESSING_AUDIT
    summary_path = output_dir / preprocessing.PREPROCESSING_SUMMARY
    cleaning_path = output_dir / clean_data.DEFAULT_AUDIT.name
    cleaning_summary_path = output_dir / clean_data.CLEANING_SUMMARY
    manifest_path = output_dir / "stage2_manifest.json"
    preprocessing_files = [Path(preprocessing.__file__), Path(clean_data.__file__), Path(__file__),
                           PROJECT_ROOT / "shared" / "constants.py", PROJECT_ROOT / "shared" / "stemmer.py",
                           PROJECT_ROOT / "shared" / "selection_reports.py"]
    preprocessing_files.extend(preprocessing.ACTIVE_DICTIONARY_PATHS)
    fingerprint = {
        "input_sha256": hashlib.sha256(df.to_csv(index=False).encode("utf-8")).hexdigest(),
        "files_sha256": {str(file.relative_to(PROJECT_ROOT)): hashlib.sha256(file.read_bytes()).hexdigest()
                         for file in preprocessing_files},
    }
    outputs = (path, preprocessed_path, audit_path, summary_path, cleaning_path, cleaning_summary_path, manifest_path)
    if not force and all(file.exists() for file in outputs):
        metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        if metadata["fingerprint"] == fingerprint:
            log.info("Stage 2 memakai cache: %s", path)
            audit = read_auto(audit_path, keep_default_na=False)
            summary = read_auto(summary_path, keep_default_na=False)
            preprocessing.report_preprocessing(output_dir, audit, summary)
            clean_data.report_cleaning(output_dir, read_auto(cleaning_path, keep_default_na=False))
            return read_auto(path, keep_default_na=False)

    preprocessed, audit, summary = preprocessing.preprocess_with_audit(df)
    save_csv(preprocessed, preprocessed_path)
    preprocessing.report_preprocessing(output_dir, audit, summary)

    result, cleaning_audit = clean_data.clean_with_details(preprocessed)
    clean_data.report_cleaning(output_dir, cleaning_audit)
    save_csv(result, path)
    save_json({"fingerprint": fingerprint, "preprocessing_version": preprocessing.PREPROCESSING_VERSION,
               "input_rows": len(df), "cleaned_rows": len(result)}, manifest_path)

    log.info("STAGE 2: %d ulasan dipreproses, %d tersisa setelah cleaning", len(preprocessed), len(result))
    return result


def export_preprocessing_excel(
    df: pd.DataFrame,
    path: Path,
) -> None:
    """Ekspor hasil preprocessing ke Excel tanpa mengubah dataset utama."""

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from shared.preprocessing import preprocess_text

    rows = []

    for _, row in df.iterrows():
        original = str(row.get("content", "") or "")

        final_text, steps = preprocess_text(
            original,
            return_steps=True,
        )

        record = {
            "reviewId": row.get("reviewId"),
            "Tanggal": row.get("at"),
            "Versi Aplikasi": row.get("appVersion"),
            "Rating": row.get("score", row.get("rating")),
            "Ulasan Awal": original,
        }

        mapping = [
            ("1_cleaning", "1. Cleaning"),
            ("2_case_folding", "2. Case Folding"),
            ("3_tokenizing", "3. Tokenizing"),
            ("4_normalization", "4. Normalisasi Slang"),
            ("5_negation", "5. Negation Handling"),
            ("6_stopwords", "6. Stopword Removal"),
            ("7_stemming", "7. Stemming"),
        ]

        for key, label in mapping:
            value = steps.get(key, "")
            if isinstance(value, list):
                value = " ".join(map(str, value))
            record[label] = value

        record["Hasil Akhir"] = final_text
        rows.append(record)

    sheet = pd.DataFrame(rows)

    summary = []
    stage_columns = [
        ("1_cleaning", "1. Cleaning"),
        ("2_case_folding", "2. Case Folding"),
        ("3_tokenizing", "3. Tokenizing"),
        ("4_normalization", "4. Normalisasi Slang"),
        ("5_negation", "5. Negation Handling"),
        ("6_stopwords", "6. Stopword Removal"),
        ("7_stemming", "7. Stemming"),
    ]

    def count_tokens(value) -> int:
        return len(str(value).split()) if value else 0

    for i, (_, label) in enumerate(stage_columns):
        before_label = (
            stage_columns[i - 1][1]
            if i > 0
            else "Ulasan Awal"
        )

        before_tokens = sheet[before_label].map(count_tokens)
        after_tokens = sheet[label].map(count_tokens)

        summary.append({
            "Tahap": label,
            "Jumlah Baris": len(sheet),
            "Total Token": int(after_tokens.sum()),
            "Rata-rata Token": round(float(after_tokens.mean()), 2),
            "Token Hilang": int((before_tokens - after_tokens).sum()),
        })

    path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        sheet.to_excel(
            writer,
            sheet_name="Tahapan Preprocessing",
            index=False,
        )
        pd.DataFrame(summary).to_excel(
            writer,
            sheet_name="Ringkasan",
            index=False,
        )

    log.info("Laporan preprocessing: %s", path)


# ============================================================================
# STAGE 3
# ============================================================================

def same_review_rows(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    columns = ["reviewId", "content", "processed_text"]
    if not set(columns).issubset(left.columns) or not set(columns).issubset(right.columns):
        return False
    for name in ("preprocessing_version", "processed_clauses"):
        if (name in left) != (name in right):
            return False
        if name in left:
            columns.append(name)
    left_rows = left[columns].fillna("").value_counts(sort=False).sort_index()
    right_rows = right[columns].fillna("").value_counts(sort=False).sort_index()
    return left_rows.equals(right_rows)


def stage3(df: pd.DataFrame, force: bool) -> pd.DataFrame:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from pipeline.labeling import LABELING_SIGNATURE_COLUMN, generate_labeling_report, label_stage3, labeling_signature

    report = STAGE3.with_name(f"{STAGE3.stem}_report.txt")
    if STAGE3.exists() and not force:
        cached = read_auto(STAGE3, keep_default_na=False)
        if (
            LABELING_SIGNATURE_COLUMN in cached
            and cached[LABELING_SIGNATURE_COLUMN].eq(labeling_signature()).all()
            and same_review_rows(df, cached)
        ):
            if not report.exists():
                report.write_text(generate_labeling_report(cached), encoding="utf-8")
            log.info("Stage 3 memakai cache: %s", STAGE3)
            return cached
    out = label_stage3(df)
    invalid = (
        set(out["sentiment_label_final"].dropna())
        - SENTIMENT_CLASSES
    )

    if invalid:
        raise ValueError(
            f"Label tidak valid: {sorted(invalid)}"
        )

    save_csv(out, STAGE3)
    report.write_text(generate_labeling_report(out), encoding="utf-8")

    log.info("STAGE 3: %d baris dilabeli dengan kamus aktif", len(out))
    log.info(
        "Distribusi:\n%s",
        out["sentiment_label_inset"].value_counts(),
    )

    return out


def check_integrated_stage3(automatic: pd.DataFrame) -> None:
    if not STAGE3_FINAL.exists():
        raise FileNotFoundError(f"Dataset canonical belum tersedia: {STAGE3_FINAL}")

    from pipeline.labeling import LABELING_SIGNATURE_COLUMN, labeling_signature

    integrated = read_auto(STAGE3_FINAL, keep_default_na=False)
    signature = labeling_signature()
    if not same_review_rows(automatic, integrated) or any(
        LABELING_SIGNATURE_COLUMN not in df or not df[LABELING_SIGNATURE_COLUMN].eq(signature).all()
        for df in (automatic, integrated)
    ):
        raise ValueError(
            "Dataset final belum sesuai dengan ulasan dan kamus aktif. "
            "Jalankan python -m pipeline.labeling, lalu python -m pipeline.integrate_expert_labels."
        )


def ensure_integrated_stage3(automatic: pd.DataFrame, force: bool) -> None:
    from pipeline.integrate_expert_labels import AUDIT_FILE, DEFAULT_EXPERT, SUMMARY_FILE, integrate, integration_input_hashes

    if not force and STAGE3_FINAL.exists() and SUMMARY_FILE.exists() and AUDIT_FILE.exists():
        summary = json.loads(SUMMARY_FILE.read_text(encoding="utf-8"))
        expected = integration_input_hashes(STAGE3, DEFAULT_EXPERT)
        expected.update(output_sha256=sha256(STAGE3_FINAL), audit_sha256=sha256(AUDIT_FILE))
        if all(summary.get(key) == value for key, value in expected.items()):
            check_integrated_stage3(automatic)
            return
    _, _, summary = integrate(STAGE3, DEFAULT_EXPERT, STAGE3_FINAL)
    log.info("STAGE 3 final: %d ulasan; integrasi pakar %s", summary["stage3_rows"], summary["matching"])
    check_integrated_stage3(automatic)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_metadata(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8-sig"))


# ============================================================================
# STAGE 4
# ============================================================================

def stage4(force: bool) -> pd.DataFrame:
    """
    Aspect detection selalu menggunakan dataset canonical:
    stage3_final_labeled.csv
    """

    from pipeline.aspect_detection import detect_all_aspects
    from pipeline.labeling import label_review

    source_hash = sha256(STAGE3_FINAL)
    manifest = STAGE4.with_suffix(".manifest.json")
    identity = {
        "dataset_sha256": source_hash,
        "aspect_detection_sha256": sha256(PROJECT_ROOT / "pipeline" / "aspect_detection.py"),
        "aspect_scoring_sha256": sha256(Path(__file__)),
    }
    if (
        not force and STAGE4.exists()
        and read_metadata(manifest) == {**identity, "aspects_sha256": sha256(STAGE4)}
    ):
        log.info("Stage 4 memakai cache: %s", STAGE4)
        return read_auto(STAGE4)

    canonical = read_auto(STAGE3_FINAL)
    validate_final_dataset(canonical)

    rows = []

    for dataset_index, row in canonical.iterrows():
        content = str(row.get("content", "") or "")
        detected = detect_all_aspects(content)

        for aspect, sentences in detected.items():
            if aspect == "Umum" or not sentences:
                continue

            aspect_text = ". ".join(sentence.rstrip(". ") for sentence in sentences).strip()
            aspect_label, score, _ = label_review(aspect_text)
            rows.append({
                "reviewId": row.get("reviewId"),
                "dataset_index": dataset_index,
                "aspect": aspect,
                "aspect_text": aspect_text,
                "aspect_sentiment_label": aspect_label,
                "aspect_sentiment_score": score,
                "content": content,
                "processed_text": row.get("processed_text"),
                "sentiment_label_inset": row.get(
                    "sentiment_label_inset"
                ),
                "sentiment_label_expert": row.get(
                    "sentiment_label_expert"
                ),
                "sentiment_label_final": row.get(
                    "sentiment_label_final"
                ),
            })

    out = pd.DataFrame(rows, columns=[
        "reviewId", "dataset_index", "aspect", "aspect_text", "aspect_sentiment_label", "aspect_sentiment_score",
        "content", "processed_text", "sentiment_label_inset", "sentiment_label_expert", "sentiment_label_final",
    ])

    if not out.empty:
        out = (
            out.drop_duplicates(
                subset=[
                    "dataset_index",
                    "aspect",
                    "aspect_text",
                ],
                keep="first",
            )
            .reset_index(drop=True)
        )

    save_csv(out, STAGE4)
    save_json({**identity, "aspects_sha256": sha256(STAGE4)}, manifest)

    log.info(
        "STAGE 4: %d baris aspek dari canonical",
        len(out),
    )

    return out


# ============================================================================
# STAGE 5 - SPLIT
# ============================================================================

def stage5_split(force: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Membuat development/holdout split stratified dari canonical dataset.

    Holdout tidak digunakan untuk pemilihan parameter.
    """

    from shared.final_config import RANDOM_STATE, STRATIFY, TEST_SIZE
    from shared.review_split import rebind_review_split, shared_review_ids, split_review_rows

    source_hash = sha256(STAGE3_FINAL)
    identity = {"dataset_sha256": source_hash, "random_state": RANDOM_STATE, "test_size": TEST_SIZE, "stratify": STRATIFY}
    metadata = read_metadata(STAGE5_META)
    trusted_membership = (
        STAGE5_DEV.exists()
        and STAGE5_HOLDOUT.exists()
        and bool(metadata.get("dataset_sha256"))
        and all(metadata.get(key) == identity[key] for key in ("random_state", "test_size", "stratify"))
        and metadata.get("development_sha256") == sha256(STAGE5_DEV)
        and metadata.get("holdout_sha256") == sha256(STAGE5_HOLDOUT)
    )
    if trusted_membership:
        development = read_auto(STAGE5_DEV, keep_default_na=False)
        holdout = read_auto(STAGE5_HOLDOUT, keep_default_na=False)
    if trusted_membership and metadata["dataset_sha256"] == source_hash and not force:
        if shared_review_ids(development, holdout):
            raise ValueError("Split Stage 5 tersimpan memiliki reviewId lintas partisi. Buat ulang Stage 5 dengan --force.")
        log.info("Stage 5 memakai cache.")
        return development, holdout

    canonical = read_auto(STAGE3_FINAL, keep_default_na=False)
    validate_final_dataset(canonical)

    preserved = None
    if trusted_membership:
        version = "preprocessing_version"
        previous_versions = set(development.get(version, ())) | set(holdout.get(version, ()))
        current_versions = set(canonical.get(version, ()))
        version_changed = (
            len(previous_versions) == len(current_versions) == 1
            and previous_versions != current_versions
        )
        preserved = rebind_review_split(canonical, development, holdout, allow_cleaning_changes=version_changed)
    if preserved is None:
        development, holdout, method = split_review_rows(
            canonical, canonical[LABEL_COLUMN], test_size=TEST_SIZE, seed=RANDOM_STATE, stratify=STRATIFY,
        )
    else:
        development, holdout = preserved
        method = metadata.get("method", "preserved_review_membership")
        if metadata["dataset_sha256"] != source_hash:
            log.info("STAGE 5: keanggotaan development dan holdout dipertahankan setelah pembaruan data ulasan.")

    development = development.rename_axis("dataset_index").reset_index()
    holdout = holdout.rename_axis("dataset_index").reset_index()

    save_csv(development, STAGE5_DEV)
    save_csv(holdout, STAGE5_HOLDOUT)

    metadata = {
        "stage": 5,
        **identity,
        "method": method,
        "development_sha256": sha256(STAGE5_DEV),
        "holdout_sha256": sha256(STAGE5_HOLDOUT),
        "total_rows": len(canonical),
        "development_rows": len(development),
        "holdout_rows": len(holdout),
        "holdout_used_for_selection": False,
        "label_distribution_total": (
            canonical[LABEL_COLUMN].value_counts().to_dict()
        ),
        "label_distribution_development": (
            development[LABEL_COLUMN].value_counts().to_dict()
        ),
        "label_distribution_holdout": (
            holdout[LABEL_COLUMN].value_counts().to_dict()
        ),
    }

    save_json(metadata, STAGE5_META)

    log.info(
        "STAGE 5: development=%d | holdout=%d",
        len(development),
        len(holdout),
    )

    return development, holdout


# ============================================================================
# STAGE 6 - EXPERIMENT SUMMARY
# ============================================================================

def evaluate_locked_cv(development: pd.DataFrame) -> dict:
    from sklearn.model_selection import cross_validate
    from scripts.train_final_model import build_final_pipeline
    from shared.final_config import CV_FOLDS, RANDOM_STATE
    from shared.review_split import cv_review_folds

    labels = development[LABEL_COLUMN].str.casefold()
    folds = cv_review_folds(development, labels, n_splits=CV_FOLDS, seed=RANDOM_STATE)
    scores = cross_validate(
        build_final_pipeline(),
        development["processed_text"], labels,
        cv=folds, scoring=("accuracy", "f1_macro"), error_score="raise",
    )
    return {
        metric: {"mean": float(scores[f"test_{metric}"].mean()), "folds": scores[f"test_{metric}"].tolist()}
        for metric in ("accuracy", "f1_macro")
    }


def stage6_experiment_summary(force: bool) -> dict:
    """Validasi konfigurasi terkunci pada development split saat ini."""
    from shared.final_config import BEST_CONFIG_PATH, CV_FOLDS, model_configuration_sha256, verify_best_config_agrees

    verify_best_config_agrees()
    development, _ = stage5_split(False)
    identity = {
        "dataset_sha256": sha256(STAGE3_FINAL), "development_sha256": sha256(STAGE5_DEV),
        "config_sha256": model_configuration_sha256(), "cv_folds": CV_FOLDS,
    }
    cached = read_metadata(STAGE6_SUMMARY)
    if not force and cached.get("identity") == identity:
        log.info("Stage 6 memakai cache validasi development.")
        return cached

    summary = {
        "stage": 6,
        "identity": identity,
        "method": "Cross-validation konfigurasi terkunci",
        "development_rows": len(development),
        "holdout_used_for_selection": False,
        "configuration_source": str(BEST_CONFIG_PATH),
        "cv": evaluate_locked_cv(development),
    }

    save_json(summary, STAGE6_SUMMARY)

    log.info("STAGE 6: Macro F1 development CV %.4f", summary["cv"]["f1_macro"]["mean"])
    return summary


# ============================================================================
# STAGE 7 - FINAL MODEL
# ============================================================================

def stage7_final(force: bool) -> None:
    """
    Melatih final model menggunakan scripts/train_final_model.py.

    best_config.json harus sudah tersedia.
    """

    from shared.final_config import (
        FINAL_CLASSIFICATION_REPORT_PATH, FINAL_CONFUSION_MATRIX_PATH, FINAL_EVALUATION_PATH,
        FINAL_METADATA_PATH, FINAL_PIPELINE_PATH, FINAL_PREDICTIONS_PATH,
        model_configuration_sha256, verify_best_config_agrees,
    )
    from scripts.train_final_model import saved_final_evaluation, save_evaluation_with_error_rates

    verify_best_config_agrees()
    stage5_split(False)
    state = {
        "dataset_sha256": sha256(STAGE3_FINAL), "development_sha256": sha256(STAGE5_DEV),
        "holdout_sha256": sha256(STAGE5_HOLDOUT), "config_sha256": model_configuration_sha256(),
    }
    artifacts = [FINAL_PIPELINE_PATH, FINAL_METADATA_PATH, FINAL_EVALUATION_PATH,
                 FINAL_CLASSIFICATION_REPORT_PATH, FINAL_CONFUSION_MATRIX_PATH, FINAL_PREDICTIONS_PATH]
    saved = saved_final_evaluation(state) if not force else None
    if saved is not None:
        save_evaluation_with_error_rates(saved)
        log.info(
            "STAGE 7 memakai model dari dataset dan split yang sama: %s", FINAL_PIPELINE_PATH,
        )
    else:
        run_python_script(
            PROJECT_ROOT
            / "scripts"
            / "train_final_model.py",
            "STAGE 7 - TRAIN FINAL MODEL",
            *(["--force"] if force else []),
        )

    STAGE7_DIR.mkdir(parents=True, exist_ok=True)

    copied = []

    for source in artifacts:
        if source.exists():
            destination = STAGE7_DIR / source.name
            shutil.copy2(source, destination)
            copied.append(str(destination))

    run_python_script(PROJECT_ROOT / "pipeline" / "validate_final_dataset.py", "STAGE 7 - VALIDASI DATASET")
    run_python_script(PROJECT_ROOT / "scripts" / "final_pipeline_audit.py", "STAGE 7 - FINAL PIPELINE AUDIT")

    save_json(
        {
            "stage": 7,
            "identity": state,
            "final_model": str(FINAL_PIPELINE_PATH),
            "artifacts": copied,
            "audit_executed": True,
        },
        STAGE7_DIR / "stage7_final_summary.json",
    )

    log.info(
        "STAGE 7 selesai. Artifact final: %d file.",
        len(copied),
    )


# ============================================================================
# STAGE 8 - ASPECT ANALYSIS
# ============================================================================

def stage8_aspect_analysis(force: bool) -> None:
    """Buat ringkasan dari skor sentimen setiap teks aspek."""
    stage4(False)
    STAGE8_DIR.mkdir(parents=True, exist_ok=True)
    output_dir = STAGE8_DIR / sha256(STAGE4)[:12]
    script = PROJECT_ROOT / "pipeline" / "per_aspect_analysis.py"
    run_python_script(
        script, "STAGE 8 - ANALISIS ASPEK",
        "--input", str(STAGE4), "--output-dir", str(output_dir),
    )
    artifacts = [output_dir / "aspect_sentiment_summary.json", output_dir / "stage4_aspects_summary.xlsx"]
    for source in artifacts:
        shutil.copy2(source, OUT / source.name)
    save_json(
        {
            "stage": 8,
            "dataset_sha256": sha256(STAGE3_FINAL),
            "aspects_sha256": sha256(STAGE4),
            "label_column": "aspect_sentiment_label",
            "artifacts": [str(path) for path in (STAGE4, *artifacts)],
        },
        STAGE8_DIR / "stage8_aspect_analysis_summary.json",
    )


def run(
    input_path: str | None = None,
    force: bool = False,
    stop_after: int = 8,
    output_dir: Path = OUT,
    from_stage: int = 1,
) -> None:
    if not 1 <= from_stage <= stop_after <= 8:
        raise ValueError("Rentang tahap harus memenuhi 1 <= from-stage <= stop-after <= 8.")

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    source = Path(input_path) if input_path else DEFAULT_INPUT
    log.info("WAYGROUND DATA PIPELINE | STAGE %d-%d | Input: %s | Force: %s", from_stage, stop_after, source, force)
    if from_stage == 1:
        d1 = stage1(source, force, output_dir)
    elif from_stage == 2:
        d1 = read_auto(STAGE1, keep_default_na=False)

    if stop_after < 2:
        return
    if from_stage <= 2:
        d2 = stage2(d1, force, output_dir)
    else:
        d2 = read_auto(STAGE2, keep_default_na=False)

    if stop_after < 3:
        return
    if from_stage <= 2:
        export_preprocessing_excel(d2, PREPROCESSING_EXCEL)

    automatic = stage3(d2, force and from_stage <= 3)
    ensure_integrated_stage3(automatic, force and from_stage <= 3)
    for number, runner in (
        (4, stage4), (5, stage5_split), (6, stage6_experiment_summary),
        (7, stage7_final), (8, stage8_aspect_analysis),
    ):
        if from_stage <= number <= stop_after:
            runner(force)

    log.info("WAYGROUND DATA PIPELINE | STAGE %d-%d SELESAI", from_stage, stop_after)


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Wayground Data Pipeline Stage 1-8"
    )

    parser.add_argument(
        "--input",
        default=None,
        help=(
            "CSV input. Default: "
            "data/02_data_akhir.csv"
        ),
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate stage yang memiliki cache.",
    )

    parser.add_argument("--output-dir", type=Path, default=OUT,
                        help="Lokasi artefak terpisah untuk run hingga Stage 2.")

    parser.add_argument(
        "--from-stage",
        type=int,
        default=1,
        choices=range(1, 9),
        help=(
            "Mulai dari stage tertentu. "
            "Contoh: --from-stage 4"
        ),
    )

    parser.add_argument(
        "--stop-after",
        type=int,
        default=8,
        choices=range(1, 9),
        help=(
            "Berhenti setelah stage tertentu. "
            "Contoh: --stop-after 5"
        ),
    )

    args = parser.parse_args()
    if args.output_dir.resolve() != OUT.resolve() and (args.from_stage != 1 or args.stop_after > 2):
        parser.error("--output-dir khusus untuk run dari Stage 1 sampai paling jauh Stage 2.")

    if args.from_stage > args.stop_after:
        parser.error("--from-stage harus lebih kecil dari atau sama dengan --stop-after.")

    run(
        input_path=args.input,
        force=args.force,
        stop_after=args.stop_after,
        output_dir=args.output_dir,
        from_stage=args.from_stage,
    )
