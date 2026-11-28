"""
Integrasi Label Pakar Wayground - FINAL v2

Perbaikan utama:
1. Mendukung file Excel maupun TSV/CSV.
2. Form pakar yang digunakan ternyata TIDAK memiliki kolom "Review ID".
   Struktur TSV aktual:
   No | Ulasan Asli | Teks Preprocessing | Label | Kesesuaian Label Awal | Catatan Pakar
3. Pencocokan memakai Review ID, teks asli yang sama setelah normalisasi,
   atau padanan terverifikasi melalui Review ID dan kedua teks asli.
4. Audit membedakan hasil cocok, ambigu, tersaring saat scraping, dan belum ditemukan.
5. Kolom "Label " (dengan spasi) dianggap sebagai LABEL PAKAR hanya
   jika tidak ada kolom yang lebih spesifik seperti "Label Pakar".
6. "Label Awal" tidak pernah dipakai sebagai label pakar.
7. Label akhir:
   - matched pakar -> label pakar
   - tidak matched -> label otomatis dari Stage 3
8. Menyimpan audit lengkap agar hasil dapat dipertanggungjawabkan saat sidang.

Default:
  stage3: data/pipeline_output/stage3_labeled.csv  (output label otomatis)
  expert: dataset/Hasil_Validasi_Pakar.tsv
  output: data/pipeline_output/stage3_final_labeled.csv  (dataset canonical)

CATATAN:
  File input default adalah stage3_labeled.csv. Bila file tersebut tidak ada,
  script memakai stage3_final_labeled.csv. Output default adalah dataset
  canonical stage3_final_labeled.csv yang dipakai eksperimen dan training.
"""
from __future__ import annotations
import csv
import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

STAGE3_INSET = PROJECT_ROOT / "data" / "pipeline_output" / "stage3_labeled.csv"
STAGE3_CANONICAL = PROJECT_ROOT / "data" / "pipeline_output" / "stage3_final_labeled.csv"
DEFAULT_EXPERT = PROJECT_ROOT / "dataset" / "Hasil_Validasi_Pakar.tsv"
REVIEW_LINKS = PROJECT_ROOT / "dataset" / "padanan_pakar_terverifikasi.json"
LANGUAGE_REVIEWS = PROJECT_ROOT / "dataset" / "tinjauan_bahasa_ulasan_pakar.json"
SCRAPING_AUDIT = PROJECT_ROOT / "data" / "03_data_audit_scraping.csv"
DEFAULT_OUTPUT = STAGE3_CANONICAL


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def default_stage3_path() -> Path:
    """Input default: tahap InSet lebih dulu, fallback ke dataset canonical."""
    if STAGE3_INSET.exists():
        return STAGE3_INSET
    return STAGE3_CANONICAL


AUDIT_DIR = PROJECT_ROOT / "output" / "audit"
AUDIT_FILE = AUDIT_DIR / "expert_label_integration.csv"
SUMMARY_FILE = AUDIT_DIR / "expert_label_summary.json"

VALID_LABELS = {"positif", "netral", "negatif"}
LANGUAGE_VERDICTS = {"Inggris", "Campuran, dominan Inggris", "Dominan Indonesia"}
LANGUAGE_REVIEW_PENDING = "Belum ditinjau"


def norm_col(value: object) -> str:
    s = "" if value is None else str(value)
    s = s.replace("\ufeff", "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def normalize_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    s = str(value).replace("\ufeff", "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def normalize_label(value: object) -> Optional[str]:
    if value is None or pd.isna(value):
        return None

    s = normalize_text(value)
    if not s:
        return None

    mapping = {
        "positif": "Positif",
        "positive": "Positif",
        "pos": "Positif",
        "1": "Positif",
        "netral": "Netral",
        "neutral": "Netral",
        "neu": "Netral",
        "0": "Netral",
        "negatif": "Negatif",
        "negative": "Negatif",
        "neg": "Negatif",
        "-1": "Negatif",
    }

    return mapping.get(s)


def detect_delimiter(path: Path) -> str:
    sample = path.read_text(encoding="utf-8-sig", errors="replace")[:10000]
    tab_count = sample.count("\t")
    comma_count = sample.count(",")
    return "\t" if tab_count >= comma_count else ","


def find_header_row(raw: pd.DataFrame) -> int:
    """
    Mendeteksi baris header form.

    Form aktual memiliki:
    No, Ulasan Asli, Teks Preprocessing, Label, ...
    Form versi lain dapat memiliki:
    Review ID, Ulasan Asli, ..., Label Pakar, ...
    """
    for i in range(min(len(raw), 80)):
        values = [norm_col(x) for x in raw.iloc[i].tolist()]
        joined = " | ".join(values)

        has_review_id = any(
            x in {"review id", "review_id", "reviewid", "id ulasan"}
            for x in values
        )
        has_no = any(x in {"no", "nomor", "no."} for x in values)
        has_original = any(
            x in {
                "ulasan asli",
                "ulasan",
                "content",
                "review",
                "teks asli",
            }
            for x in values
        )
        has_label = any("label" in x for x in values)

        if (has_review_id or has_no) and has_original and has_label:
            return i

    raise ValueError(
        "Header tabel pakar tidak ditemukan. "
        "Form TSV yang diterima harus memiliki minimal kolom "
        "'No' atau 'Review ID', kolom 'Ulasan Asli', dan kolom label."
    )


def read_table(path: Path) -> Tuple[pd.DataFrame, int]:
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")

    suffix = path.suffix.lower()

    if suffix in {".tsv", ".txt"}:
        sep = "\t" if suffix == ".tsv" else detect_delimiter(path)
        raw = pd.read_csv(
            path,
            sep=sep,
            header=None,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
        )
    elif suffix == ".csv":
        raw = pd.read_csv(
            path,
            header=None,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
        )
    elif suffix in {".xlsx", ".xls"}:
        raw = pd.read_excel(path, header=None, dtype=str)
        raw = raw.fillna("")
    else:
        raise ValueError(f"Format expert tidak didukung: {suffix}")

    header_row = find_header_row(raw)
    header = [str(x).strip() for x in raw.iloc[header_row].tolist()]

    data = raw.iloc[header_row + 1:].copy()
    data.columns = header
    data = data.reset_index(drop=True)

    # Hilangkan kolom kosong/Unnamed yang seluruhnya kosong.
    keep_cols = []
    for c in data.columns:
        values = data[c].astype(str).str.strip()
        if not values.eq("").all():
            keep_cols.append(c)
    data = data[keep_cols]

    return data, header_row


def find_column(
    df: pd.DataFrame,
    exact_names: List[str],
    contains_names: Optional[List[str]] = None,
) -> Optional[str]:
    contains_names = contains_names or []
    mapping = {norm_col(c): c for c in df.columns}

    for name in exact_names:
        key = norm_col(name)
        if key in mapping:
            return mapping[key]

    for c in df.columns:
        key = norm_col(c)
        if any(term in key for term in contains_names):
            return c

    return None


def select_expert_label_column(df: pd.DataFrame) -> str:
    """
    Prioritas label pakar.

    Penting:
    "Label Awal" TIDAK boleh dipilih sebagai label pakar.

    Pada TSV aktual, kolomnya bernama "Label " sehingga setelah trim
    menjadi "label". Kolom tersebut dipakai sebagai label pakar karena
    form memang hanya menyediakan satu kolom label yang diisi pakar.
    """
    # Paling aman jika form eksplisit.
    explicit = [
        "label pakar",
        "label expert",
        "hasil label pakar",
        "expert label",
        "sentiment label expert",
        "sentiment_label_expert",
        "label final",
    ]

    col = find_column(df, explicit)
    if col:
        return col

    # Form aktual: "Label " -> setelah normalisasi menjadi "label".
    generic = find_column(df, ["label"])
    if generic:
        return generic

    # Jangan pernah jatuh ke "label awal".
    candidates = []
    for c in df.columns:
        n = norm_col(c)
        if "label" in n and "awal" not in n:
            candidates.append(c)

    if len(candidates) == 1:
        return candidates[0]

    raise ValueError(
        "Kolom label pakar tidak ditemukan. "
        "Kolom 'Label Awal' tidak dianggap sebagai label pakar."
    )


def find_original_text_column(df: pd.DataFrame) -> str:
    col = find_column(
        df,
        ["ulasan asli", "content", "review", "teks asli", "ulasan"],
    )
    if col:
        return col

    raise ValueError(
        "Kolom 'Ulasan Asli' tidak ditemukan pada form pakar."
    )


def find_review_id_column(df: pd.DataFrame) -> Optional[str]:
    return find_column(
        df,
        ["review id", "review_id", "reviewid", "id ulasan"],
    )


def find_expert_number_column(df: pd.DataFrame) -> Optional[str]:
    return find_column(df, ["no", "nomor", "no."])


def find_stage3_text_column(df: pd.DataFrame) -> str:
    for name in [
        "content",
        "ulasan asli",
        "review",
        "text",
        "original_text",
    ]:
        col = find_column(df, [name])
        if col:
            return col

    raise ValueError(
        "Kolom teks asli/content tidak ditemukan pada stage3."
    )


def find_stage3_review_id_column(df: pd.DataFrame) -> Optional[str]:
    return find_column(
        df,
        ["review id", "review_id", "reviewid"],
    )


def find_stage3_inset_column(df: pd.DataFrame) -> str:
    candidates = [
        "sentiment_label_inset",
        "label_inset",
        "sentiment_label",
        "label",
    ]

    for name in candidates:
        col = find_column(df, [name])
        if col:
            return col

    raise ValueError(
        "Kolom label InSet tidak ditemukan pada stage3."
    )


def read_stage3(path: Path) -> pd.DataFrame:
    """
    Membaca stage3_final_labeled.csv secara robust.

    Tidak menggunakan on_bad_lines='skip' karena data penelitian
    tidak boleh hilang secara diam-diam.
    """
    if not path.exists():
        raise FileNotFoundError(f"Stage3 tidak ditemukan: {path}")

    # Header menunjukkan delimiter tanpa terganggu tanda baca teks dan JSON klausa.
    with path.open(encoding="utf-8-sig") as stream:
        header = stream.readline()
    if not header:
        raise ValueError(f"Stage3 kosong: {path}")
    delimiter = max((",", "\t", ";", "|"), key=header.count)

    print(
        f"[STAGE3] Delimiter terdeteksi: "
        f"{repr(delimiter)}"
    )

    # Coba parser Python terlebih dahulu karena lebih toleran
    # terhadap CSV dengan quoting yang tidak sempurna.
    try:
        df = pd.read_csv(
            path,
            sep=delimiter,
            engine="python",
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
            quotechar='"',
        )
    except Exception as exc:
        raise ValueError(
            f"Gagal membaca Stage3 sebagai CSV.\n"
            f"File   : {path}\n"
            f"Delimiter terdeteksi: {repr(delimiter)}\n"
            f"Error  : {exc}"
        ) from exc

    if df.empty:
        raise ValueError("Stage3 berhasil dibaca tetapi tidak memiliki data.")

    # Normalisasi nama kolom.
    df.columns = [
        str(c).replace("\ufeff", "").strip()
        for c in df.columns
    ]

    print(f"[STAGE3] Rows    : {len(df):,}")
    print(f"[STAGE3] Columns : {len(df.columns)}")

    print("[STAGE3] Kolom:")
    for col in df.columns:
        print(f"  - {col}")

    return df

def prepare_expert(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    id_col = find_review_id_column(df)
    no_col = find_expert_number_column(df)
    text_col = find_original_text_column(df)
    label_col = select_expert_label_column(df)

    work = df.copy()

    work["_expert_label"] = work[label_col].map(normalize_label)
    work["_expert_text_norm"] = work[text_col].map(normalize_text)

    if id_col:
        work["_expert_review_id"] = work[id_col].astype(str).str.strip()
    else:
        work["_expert_review_id"] = ""

    if no_col:
        work["_expert_no"] = work[no_col].astype(str).str.strip()
    else:
        work["_expert_no"] = ""

    raw_count = len(work)

    invalid_label_count = int(
        (
            work["_expert_text_norm"].ne("")
            & work[label_col].fillna("").astype(str).str.strip().ne("")
            & work["_expert_label"].isna()
        ).sum()
    )
    work = work[work["_expert_text_norm"].ne("") & work["_expert_label"].notna()].copy()

    metadata = {
        "expert_rows_raw": raw_count,
        "expert_rows_valid": len(work),
        "expert_rows_invalid_or_blank": raw_count - len(work),
        "invalid_label_count": invalid_label_count,
        "expert_review_id_available": bool(id_col),
        "expert_number_column": no_col,
        "expert_text_column": text_col,
        "expert_label_column": label_col,
    }

    return work, metadata


def read_review_links(path: Path):
    """Muat pasangan yang sudah diperiksa melalui teks pakar, reviewId, dan teks Stage 3."""
    entries = json.loads(path.read_text(encoding="utf-8"))
    links = {}
    for entry in entries:
        key = (str(entry["expert_no"]).strip(), normalize_text(entry["expert_text"]))
        if not all(key) or key in links or not entry["review_id"].strip() or not normalize_text(entry["stage3_text"]):
            raise ValueError(f"Padanan pakar kosong atau duplikat pada {path.name}, nomor {key[0]}.")
        links[key] = entry
    return links


def read_language_reviews(path: Path):
    reviews = {}
    for entry in json.loads(path.read_text(encoding="utf-8")):
        key = (entry["review_id"].strip(), normalize_text(entry["expert_text"]))
        verdict = entry["verdict"]
        evidence = entry["evidence"].strip()
        if not all(key) or key in reviews or verdict not in LANGUAGE_VERDICTS or not evidence:
            raise ValueError(f"Tinjauan bahasa tidak sah atau duplikat di {path.name}, reviewId {key[0]}.")
        reviews[key] = (verdict, evidence)
    return reviews


def scraping_audit_path(stage3_path: Path):
    canonical_paths = {STAGE3_INSET.resolve(), STAGE3_CANONICAL.resolve()}
    if stage3_path.resolve() in canonical_paths and SCRAPING_AUDIT.is_file():
        return SCRAPING_AUDIT
    return None


def integration_input_hashes(stage3_path: Path, expert_path: Path):
    scraping = scraping_audit_path(stage3_path)
    return {
        "stage3_sha256": file_sha256(stage3_path),
        "expert_sha256": file_sha256(expert_path),
        "padanan_pakar_sha256": file_sha256(REVIEW_LINKS),
        "audit_scraping_sha256": file_sha256(scraping) if scraping else None,
        "tinjauan_bahasa_sha256": file_sha256(LANGUAGE_REVIEWS) if scraping else None,
    }


def match_expert_labels(
    stage3: pd.DataFrame,
    expert: pd.DataFrame,
    *,
    review_links=None,
    scraping_audit: Optional[pd.DataFrame] = None,
    language_reviews=None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Cocokkan label pakar tanpa menulis artefak pipeline."""
    expert_raw, expert_meta = prepare_expert(expert)
    if review_links is None:
        review_links = read_review_links(REVIEW_LINKS)

    stage3_id_col = find_stage3_review_id_column(stage3)
    stage3_text_col = find_stage3_text_column(stage3)
    stage3_inset_col = find_stage3_inset_column(stage3)

    result = stage3.copy()

    # Preserve original InSet explicitly.
    result["sentiment_label_inset"] = result[stage3_inset_col].map(
        normalize_label
    )

    result["sentiment_label_expert"] = ""
    result["sentiment_label_final"] = result["sentiment_label_inset"]
    result["label_source"] = "InSet"
    result["expert_validation_status"] = "Tidak tervalidasi"

    result["_stage3_text_norm"] = result[stage3_text_col].map(
        normalize_text
    )

    if stage3_id_col:
        result["_stage3_review_id"] = (
            result[stage3_id_col].astype(str).str.strip()
        )
    else:
        result["_stage3_review_id"] = ""

    # Build indexes.
    stage_id_index: Dict[str, List[int]] = {}
    if stage3_id_col:
        for idx, rid in result["_stage3_review_id"].items():
            if rid:
                stage_id_index.setdefault(rid, []).append(idx)

    text_index: Dict[str, List[int]] = {}
    for idx, txt in result["_stage3_text_norm"].items():
        if txt:
            text_index.setdefault(txt, []).append(idx)

    scraping_index = defaultdict(list)
    if scraping_audit is not None:
        audit_source = scraping_audit[["content", "status", "reason", "reviewId"]].assign(
            language_detected=scraping_audit.get("language_detected", ""),
            language_confidence=scraping_audit.get("language_confidence", ""),
        ).fillna("")
        for row in audit_source.itertuples(index=False):
            scraping_index[normalize_text(row.content)].append(row)
        if language_reviews is None:
            language_reviews = read_language_reviews(LANGUAGE_REVIEWS)

    # Expert ID index.
    expert_id_index: Dict[str, List[int]] = {}
    for idx, rid in expert_raw["_expert_review_id"].items():
        if rid:
            expert_id_index.setdefault(rid, []).append(idx)

    audit_rows = []
    assigned = set()

    counters = {
        "matched_review_id": 0,
        "matched_content_unique": 0,
        "matched_verified_link": 0,
        "excluded_scraping": 0,
        "unmatched": 0,
        "ambiguous_content": 0,
        "expert_duplicate_review_id": 0,
        "label_same": 0,
        "label_changed": 0,
    }

    # Detect duplicate expert Review IDs.
    counters["expert_duplicate_review_id"] = sum(
        1 for rid, rows in expert_id_index.items() if len(rows) > 1
    )

    for _, erow in expert_raw.iterrows():
        expert_no = erow["_expert_no"]
        expert_rid = erow["_expert_review_id"]
        expert_text = erow["_expert_text_norm"]
        expert_label = erow["_expert_label"]

        matched_idx: Optional[int] = None
        match_method = ""
        status = ""
        match_detail = ""
        scraping_status = ""
        scraping_review_id = ""

        # 1. Exact Review ID, jika tersedia di kedua file.
        if expert_rid and stage3_id_col:
            candidates = stage_id_index.get(expert_rid, [])

            if len(candidates) == 1:
                matched_idx = candidates[0]
                match_method = "Review ID exact"
                status = "Matched"
                counters["matched_review_id"] += 1
            elif len(candidates) > 1:
                exact_text = [idx for idx in candidates if result.at[idx, "_stage3_text_norm"] == expert_text]
                if len(exact_text) == 1:
                    matched_idx = exact_text[0]
                    match_method = "Review ID dan Ulasan Asli exact"
                    status = "Matched"
                    counters["matched_review_id"] += 1
                else:
                    status = "Ambiguous Review ID"
                    match_method = "Review ID duplicate"
                    counters["ambiguous_content"] += 1

        # 2. Jika Review ID tidak tersedia, exact normalized content.
        if matched_idx is None and not status:
            candidates = text_index.get(expert_text, [])

            if len(candidates) == 1:
                matched_idx = candidates[0]
                match_method = "Ulasan Asli exact normalized"
                status = "Matched"
                counters["matched_content_unique"] += 1
            elif len(candidates) > 1:
                status = "Ambiguous content duplicate"
                match_method = "Ulasan Asli duplicate"
                counters["ambiguous_content"] += 1

        if matched_idx is None and not status:
            link = review_links.get((expert_no, expert_text))
            if link and (not expert_rid or expert_rid == link["review_id"]):
                expected_text = normalize_text(link["stage3_text"])
                candidates = [
                    idx for idx in stage_id_index.get(link["review_id"], [])
                    if result.at[idx, "_stage3_text_norm"] == expected_text
                ]
                if len(candidates) == 1:
                    matched_idx = candidates[0]
                    status = "Matched"
                    match_method = "Review ID padanan terverifikasi"
                    match_detail = link["reason"]
                    counters["matched_verified_link"] += 1
                else:
                    match_detail = "Review ID dan teks Stage 3 dari padanan tidak lagi cocok secara unik."

        if matched_idx is None and not status:
            exclusions = scraping_index.get(expert_text, [])
            if exclusions and all(row.status.startswith("DROP_") for row in exclusions):
                status = "Excluded by scraping"
                match_method = "Ulasan Asli cocok di audit scraping"
                scraping_status = " | ".join(sorted({row.status for row in exclusions}))
                scraping_review_id = " | ".join(sorted({row.reviewId for row in exclusions if row.reviewId}))
                match_detail = " | ".join(sorted({row.reason for row in exclusions if row.reason}))
                counters["excluded_scraping"] += 1
            else:
                status = "Unmatched"
                match_method = "Tidak ditemukan"
                counters["unmatched"] += 1

        if matched_idx is not None:
            if matched_idx in assigned:
                raise ValueError(f"Anotasi pakar nomor {expert_no} cocok dengan ulasan Stage 3 yang sudah dipasangkan.")
            assigned.add(matched_idx)
            old_label = normalize_label(
                result.at[matched_idx, "sentiment_label_inset"]
            )

            result.at[matched_idx, "sentiment_label_expert"] = expert_label
            result.at[matched_idx, "sentiment_label_final"] = expert_label
            result.at[matched_idx, "label_source"] = "Expert"
            result.at[
                matched_idx, "expert_validation_status"
            ] = "Tervalidasi pakar"

            if old_label == expert_label:
                counters["label_same"] += 1
                label_result = "Sama"
            else:
                counters["label_changed"] += 1
                label_result = "Berubah"

            stage_rid = (
                result.at[matched_idx, "_stage3_review_id"]
                if stage3_id_col
                else ""
            )

            audit_rows.append(
                {
                    "expert_no": expert_no,
                    "expert_review_id": expert_rid,
                    "expert_text": erow[expert_meta["expert_text_column"]],
                    "stage3_review_id": stage_rid,
                    "stage3_text": result.at[matched_idx, stage3_text_col],
                    "match_method": match_method,
                    "match_status": status,
                    "match_detail": match_detail,
                    "scraping_status": scraping_status,
                    "scraping_review_id": scraping_review_id,
                    "expert_label": expert_label,
                    "inset_label": old_label or "",
                    "label_result": label_result,
                }
            )
        else:
            language_details = {}
            if status == "Excluded by scraping":
                language_rows = [row for row in exclusions if row.status == "DROP_LANGUAGE"]
                if language_rows:
                    language_ids = {row.reviewId for row in language_rows}
                    review_key = (next(iter(language_ids)), expert_text) if len(language_ids) == 1 else None
                    verdict, evidence = language_reviews.get(review_key, (LANGUAGE_REVIEW_PENDING, ""))
                    language_details = {
                        "scraping_language_detected": " | ".join(sorted({row.language_detected for row in language_rows if row.language_detected})),
                        "scraping_language_score": " | ".join(sorted({str(row.language_confidence) for row in language_rows if row.language_confidence != ""})),
                        "language_review_result": verdict,
                        "language_review_evidence": evidence,
                    }
            audit_rows.append(
                {
                    "expert_no": expert_no,
                    "expert_review_id": expert_rid,
                    "expert_text": erow[expert_meta["expert_text_column"]],
                    "stage3_review_id": "",
                    "stage3_text": "",
                    "match_method": match_method,
                    "match_status": status,
                    "match_detail": match_detail,
                    "scraping_status": scraping_status,
                    "scraping_review_id": scraping_review_id,
                    "expert_label": expert_label,
                    "inset_label": "",
                    "label_result": "",
                    **language_details,
                }
            )

    # Clean helper columns.
    result = result.drop(
        columns=[
            "_stage3_text_norm",
            "_stage3_review_id",
        ],
        errors="ignore",
    )

    # Ensure all unvalidated rows remain InSet.
    mask_unvalidated = result["expert_validation_status"].eq(
        "Tidak tervalidasi"
    )
    result.loc[mask_unvalidated, "sentiment_label_final"] = result.loc[
        mask_unvalidated, "sentiment_label_inset"
    ]

    # Audit dataframe.
    audit_df = pd.DataFrame(audit_rows, columns=[
        "expert_no", "expert_review_id", "expert_text", "stage3_review_id", "stage3_text",
        "match_method", "match_status", "match_detail", "scraping_status", "scraping_review_id",
        "expert_label", "inset_label", "label_result",
        "scraping_language_detected", "scraping_language_score", "language_review_result", "language_review_evidence",
    ]).fillna("")
    matched_count = counters["label_same"] + counters["label_changed"]
    unmatched_count = counters["excluded_scraping"] + counters["unmatched"] + counters["ambiguous_content"]
    if len(expert_raw) != matched_count + unmatched_count:
        raise ValueError("Jumlah status integrasi tidak cocok dengan jumlah anotasi pakar.")
    excluded = audit_df["match_status"].eq("Excluded by scraping")

    final_counts = (
        result["sentiment_label_final"]
        .fillna("")
        .value_counts()
        .to_dict()
    )

    status_counts = (
        result["expert_validation_status"]
        .fillna("")
        .value_counts()
        .to_dict()
    )

    summary = {
        "stage3_rows": int(len(stage3)),
        "expert_meta": expert_meta,
        "stage3_review_id_available": bool(stage3_id_col),
        "stage3_review_id_column": stage3_id_col,
        "stage3_text_column": stage3_text_col,
        "stage3_inset_column": stage3_inset_col,
        "matched_expert_count": matched_count,
        "matching": counters,
        "scraping_exclusions": audit_df.loc[excluded, "scraping_status"].value_counts().to_dict(),
        "language_review_counts": audit_df.loc[audit_df["language_review_result"].ne(""), "language_review_result"].value_counts().to_dict(),
        "final_label_counts": final_counts,
        "validation_status_counts": status_counts,
        "methodological_note": (
            "Pencocokan memakai Review ID, teks yang sama setelah normalisasi, atau padanan terverifikasi. "
            "Status eksklusi berasal dari audit scraping yang cocok dengan kohort Stage 3."
        ),
    }

    return result, audit_df, summary


def integrate(
    stage3_path: Path,
    expert_path: Path,
    output_path: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    input_hashes = integration_input_hashes(stage3_path, expert_path)
    stage3 = read_stage3(stage3_path)
    scraping_file = scraping_audit_path(stage3_path)
    scraping = None
    id_column = find_stage3_review_id_column(stage3)
    if scraping_file is not None and id_column:
        candidate = pd.read_csv(scraping_file, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        kept = candidate.loc[candidate["status"].eq("KEEP_FINAL")]
        scraped_keys = set(zip(kept["reviewId"], kept["content"].map(normalize_text)))
        text_column = find_stage3_text_column(stage3)
        stage3_keys = set(zip(stage3[id_column].str.strip(), stage3[text_column].map(normalize_text)))
        if stage3_keys and stage3_keys <= scraped_keys:
            scraping = candidate
    result, audit_df, summary = match_expert_labels(
        stage3, read_table(expert_path)[0], scraping_audit=scraping,
    )
    summary.update(
        stage3_file=str(stage3_path), expert_file=str(expert_path), output_file=str(output_path),
        padanan_pakar_file=str(REVIEW_LINKS), audit_scraping_file=str(scraping_file) if scraping_file else None,
        audit_scraping_digunakan=scraping is not None,
        tinjauan_bahasa_file=str(LANGUAGE_REVIEWS) if scraping is not None else None,
    )
    if "labeling_signature" in result:
        summary["labeling_signatures"] = sorted(result["labeling_signature"].unique())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    audit_df.to_csv(AUDIT_FILE, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)
    summary.update(input_hashes, output_sha256=file_sha256(output_path), audit_sha256=file_sha256(AUDIT_FILE))

    SUMMARY_FILE.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return result, audit_df, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Integrasi label pakar ke stage3 secara aman."
    )
    parser.add_argument(
        "--stage3",
        type=Path,
        default=None,
        help=(
            "Dataset berlabel otomatis dari Stage 3. "
            "Default: data/pipeline_output/stage3_labeled.csv, "
            "fallback stage3_final_labeled.csv."
        ),
    )
    parser.add_argument(
        "--expert",
        type=Path,
        default=DEFAULT_EXPERT,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    stage3_path = args.stage3 if args.stage3 is not None else default_stage3_path()

    print("=" * 78)
    print("INTEGRASI LABEL PAKAR WAYGROUND")
    print("=" * 78)
    print(f"[STAGE3] {stage3_path}")
    print(f"[EXPERT] {args.expert}")
    print(f"[OUTPUT] {args.output}")
    print()

    final_df, audit_df, summary = integrate(
        stage3_path=stage3_path,
        expert_path=args.expert,
        output_path=args.output,
    )

    m = summary["matching"]

    print("[HASIL]")
    print(f"  Stage3 rows                 : {summary['stage3_rows']}")
    print(
        f"  Expert rows valid           : "
        f"{summary['expert_meta']['expert_rows_valid']}"
    )
    print(f"  Matched Review ID           : {m['matched_review_id']}")
    print(f"  Matched content unique      : {m['matched_content_unique']}")
    print(f"  Padanan terverifikasi       : {m['matched_verified_link']}")
    print(f"  Total terintegrasi          : {summary['matched_expert_count']}")
    print(f"  Tersaring saat scraping     : {m['excluded_scraping']}")
    for reason, count in summary["scraping_exclusions"].items():
        print(f"    {reason:<22} : {count}")
    for verdict, count in summary["language_review_counts"].items():
        print(f"    Tinjauan teks - {verdict}: {count}")
    print(f"  Unmatched expert            : {m['unmatched']}")
    print(f"  Ambiguous                   : {m['ambiguous_content']}")
    print(f"  Label sama                  : {m['label_same']}")
    print(f"  Label berubah               : {m['label_changed']}")
    print()
    print("[FILE OUTPUT]")
    print(f"  Final dataset : {args.output}")
    print(f"  Audit         : {AUDIT_FILE}")
    print(f"  Summary       : {SUMMARY_FILE}")
    print()
    print("[SELESAI] Integrasi label pakar berhasil.")


if __name__ == "__main__":
    main()
