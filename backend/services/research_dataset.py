"""Read the research dataset and its saved selection and split artifacts."""

import csv
import hashlib
import io
import json

from shared.final_config import DATASET_RELATIVE_PATH, LABEL_COLUMN, PROJECT_ROOT
from shared.labels import CANONICAL_CLASSES, distribution, normalize_label

DATA = PROJECT_ROOT / "data"
OUTPUT = DATA / "pipeline_output"
SPLIT = OUTPUT / "stage5_split"
STAGES = {
    "raw": (DATA / "03_data_audit_scraping.csv", ","),
    "indonesian": (DATA / "01_semua_data.csv", ","),
    "period": (DATA / "02_data_akhir_dedup.csv", ","),
    "scraped": (DATA / "02_data_akhir.csv", ","),
    "preprocessing": (OUTPUT / "stage2_audit_cleaning.csv", ";"),
    "cleaned": (OUTPUT / "stage2_preprocessed_new.csv", ";"),
    "lexicon": (OUTPUT / "stage3_labeled.csv", ";"),
    "canonical": (PROJECT_ROOT / DATASET_RELATIVE_PATH, ","),
    "development": (SPLIT / "development.csv", ";"),
    "holdout": (SPLIT / "holdout.csv", ";"),
}
FINAL_STAGES = ("canonical", "development", "holdout")


def read_manifest(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def stage_counts(scraping, preprocessing, identity):
    counts = scraping["counts"]
    return {
        "raw": counts["collected"], "indonesian": counts["language_snapshot"],
        "period": counts["in_period"], "scraped": counts["output"],
        "preprocessing": preprocessing["input_rows"], "cleaned": preprocessing["cleaned_rows"],
        "lexicon": preprocessing["cleaned_rows"], "canonical": identity["dataset_rows"],
        "development": identity["development_rows"], "holdout": identity["holdout_rows"],
    }


def stage_rows(stage, identity, expected, digest=None):
    path, delimiter = STAGES[stage]
    identity_key = {"canonical": "dataset_sha256", "development": "development_sha256", "holdout": "holdout_sha256"}
    if stage in identity_key:
        digest = identity[identity_key[stage]]
    data = path.read_bytes()
    if digest and hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path.name} berbeda dari artefak penelitian yang tercatat.")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), delimiter=delimiter))
    if len(rows) != expected:
        raise ValueError(f"Jumlah baris {path.name} berbeda dari manifest penelitian.")
    return rows


def read_totals(path, delimiter, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [
            {"key": row["tahap"], **{name: int(row[name]) for name in fields}}
            for row in csv.DictReader(stream, delimiter=delimiter)
        ]


def overview(identity):
    scraping = read_manifest(DATA / "scraping_manifest.json")
    preprocessing = read_manifest(OUTPUT / "stage2_manifest.json")
    split = read_manifest(SPLIT / "split_metadata.json")
    split_keys = ("dataset_sha256", "development_sha256", "holdout_sha256", "random_state")
    if any(split[key] != identity[key] for key in split_keys):
        raise ValueError("Metadata split berbeda dari model penelitian aktif.")
    counts = stage_counts(scraping, preprocessing, identity)
    stages = {stage: {"count": counts[stage], "file": path.name} for stage, (path, _) in STAGES.items()}
    membership = {}
    for stage in FINAL_STAGES:
        rows = stage_rows(stage, identity, counts[stage])
        labels = distribution(row[LABEL_COLUMN] for row in rows)
        if sum(labels.values()) != len(rows):
            raise ValueError("Dataset penelitian memiliki label yang tidak dikenal.")
        stages[stage].update(sentiment=labels, expert=sum(row["label_source"].casefold() == "expert" for row in rows))
        if stage != "canonical":
            membership[stage] = {int(row["dataset_index"]) for row in rows}
    dev, holdout = membership["development"], membership["holdout"]
    if (len(dev) != counts["development"] or len(holdout) != counts["holdout"]
            or dev & holdout or dev | holdout != set(range(counts["canonical"]))):
        raise ValueError("Keanggotaan development dan holdout berbeda dari baris dataset final.")
    selected_counts = ("masuk", "dikeluarkan", "tersisa")
    return {
        "stages": stages,
        "period": scraping["period"],
        "timezone": scraping["region_timezone"],
        "preprocessing_version": preprocessing["preprocessing_version"],
        "scraping_selection": read_totals(DATA / "03_ringkasan_seleksi_scraping.csv", ",", selected_counts),
        "preprocessing": read_totals(OUTPUT / "stage2_ringkasan_preprocessing.csv", ";",
                                     ("masuk", "teks_berubah", "menjadi_kosong", "tersisa")),
        "cleaning_selection": read_totals(OUTPUT / "stage2_ringkasan_cleaning.csv", ";", selected_counts),
        "split": {key: split[key] for key in ("stratify", "test_size", "random_state")},
    }


def browse(stage, identity, search="", sentiment="", status=""):
    scraping = read_manifest(DATA / "scraping_manifest.json")
    counts = stage_counts(scraping, read_manifest(OUTPUT / "stage2_manifest.json"), identity)
    digests = {
        "indonesian": scraping["source_sha256"],
        "scraped": read_manifest(OUTPUT / "stage1_manifest.json")["sha256"],
    }
    raw = stage_rows(stage, identity, counts[stage], digests.get(stage))
    rows = []
    statuses = sorted({row["status"] for row in raw if row.get("status")})
    for index, row in enumerate(raw):
        original = row["content"]
        review_id = row["reviewId"]
        processed = row.get("processed_text")
        if search and not any(search in value.casefold() for value in (original, review_id, processed or "")):
            continue
        if status and status != row.get("status"):
            continue
        label = normalize_label(row.get("sentiment_label" if stage == "lexicon" else LABEL_COLUMN))
        if sentiment and sentiment != label:
            continue
        rows.append({
            "index": int(row.get("dataset_index", index)), "review_id": review_id, "original": original,
            "date": row.get("tanggal", row.get("at")), "rating": row["rating"], "processed": processed,
            "sentiment": label if label in CANONICAL_CLASSES else None,
            "lexicon_label": normalize_label(row.get("sentiment_label")),
            "label_source": row.get("label_source"), "status": row.get("status"), "reason": row.get("reason"),
        })
    return rows, statuses
