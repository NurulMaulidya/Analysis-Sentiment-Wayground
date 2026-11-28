"""
Google Play Review Scraper - Wayground / Quizizz
Alur:
1. Scrape review Google Play dengan locale Indonesia.
2. Validasi bahasa dan pertahankan review berbahasa Indonesia.
3. Simpan seluruh review Indonesia hasil scraping -> 01_semua_data.csv
4. Filter periode penelitian -> 02_data_akhir_dedup.csv
5. Hapus konten kosong dan duplikat teks mentah -> 02_data_akhir.csv
6. Simpan audit scraping dan audit proses.
Periode penelitian:
01 Januari 2024 sampai 30 Juni 2026, inklusif (WIB).
Periode penelitian mencakup ulasan sebelum dan sesudah perubahan nama
Quizizz menjadi Wayground pada aplikasi Google Play yang sama.
Catatan:
- Parameter lang="id" dan country="id" digunakan saat scraping.
- Validasi bahasa tambahan dilakukan setelah review diterima.
- Filter tanggal dilakukan SETELAH seluruh data hasil scraping dikumpulkan.
- Deduplikasi berdasarkan konten. reviewId yang sama dapat memiliki versi teks berbeda.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
import pandas as pd
from tqdm import tqdm
# ============================================================================
# PROJECT PATH
# ============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.constants import FINAL_OUTPUT_COLUMNS, RAW_DATE_COLUMN
from shared.selection_reports import export_selections, print_stage_summary, selection_folder
# ============================================================================
# OUTPUT
# ============================================================================
OUTPUT_RAW = DATA_DIR / "01_semua_data.csv"
OUTPUT_PERIOD = DATA_DIR / "02_data_akhir_dedup.csv"
OUTPUT_FINAL = DATA_DIR / "02_data_akhir.csv"
OUTPUT_AUDIT = DATA_DIR / "03_data_audit_scraping.csv"
OUTPUT_SELECTION_SUMMARY = DATA_DIR / "03_ringkasan_seleksi_scraping.csv"
OUTPUT_PASS_AUDIT = DATA_DIR / "03_data_audit_scraping_passes.csv"
OUTPUT_MANIFEST = DATA_DIR / "scraping_manifest.json"
SELECTION_STAGES = {
    "DROP_INVALID_RATING": ("Validasi rating", "01_rating_tidak_valid.csv"),
    "DROP_LANGUAGE": ("Validasi bahasa Indonesia", "02_di_luar_bahasa_indonesia.csv"),
    "DROP_PERIOD": ("Filter periode", "03_di_luar_periode.csv"),
    "DROP_EMPTY_CONTENT": ("Konten mentah kosong", "04_konten_mentah_kosong.csv"),
    "DROP_DUPLICATE_CONTENT": ("Duplikat konten", "05_duplikat_konten.csv"),
}
# ============================================================================
# RESEARCH CONFIGURATION
# ============================================================================
APP_NAME = "Wayground (Quizizz)"
PACKAGE_NAME = "com.quizizz_mobile"
LANGUAGE = "id"
COUNTRY = "id"
START_DATE = pd.Timestamp("2024-01-01 00:00:00")
END_DATE_EXCLUSIVE = pd.Timestamp("2026-07-01 00:00:00")
END_DATE_INCLUSIVE = END_DATE_EXCLUSIVE - pd.Timedelta(nanoseconds=1)
RESEARCH_TIMEZONE = timezone(timedelta(hours=7), "WIB")
BATCH_SIZE = 200
# None = teruskan pagination sampai continuation_token habis.
# Nilai integer hanya sebagai safety limit jika memang diperlukan.
MAX_BATCHES_PER_PASS: Optional[int] = None
REQUEST_DELAY_SECONDS = 1.0
MAX_RETRIES = 5
RETRY_BASE_DELAY_SECONDS = 2.0
ENABLE_RATING_FALLBACK = True
RATINGS = (1, 2, 3, 4, 5)
LANGUAGE_MIN_WORDS = 5
ENGLISH_REJECT_PROBABILITY = 0.90
# Jika aktif, final tidak dianggap valid apabila scraper belum mencapai
# tanggal awal penelitian.
REQUIRE_START_DATE_COVERAGE = True
# ============================================================================
# DEPENDENCIES
# ============================================================================
try:
    from google_play_scraper import Sort, reviews
except ImportError:
    Sort = reviews = None
try:
    from langdetect import detect_langs
    LANGDETECT_AVAILABLE = True
except ImportError:
    detect_langs = None
    LANGDETECT_AVAILABLE = False
# ============================================================================
# INDONESIAN LANGUAGE VALIDATION
# ============================================================================
INDONESIAN_HINTS = {
    "yang", "dan", "di", "ke", "dari", "untuk", "dengan",
    "tidak", "bisa", "sangat", "bagus", "aplikasi", "belajar",
    "saya", "aku", "ini", "itu", "nya", "karena", "kalau",
    "sudah", "belum", "lagi", "ada", "lebih", "kurang", "tolong",
    "terima", "kasih", "main", "game", "kuis", "soal", "guru",
    "siswa", "sekolah", "aja", "juga", "buat", "dalam",
    "pakai", "pake", "bikin", "mau", "suka", "jelek", "error",
    "login", "masuk", "keluar", "akun", "kelas", "tugas",
}
ENGLISH_HINTS = {
    "the", "this", "that", "is", "are", "was", "were", "and",
    "or", "with", "for", "from", "very", "good", "great", "bad",
    "app", "application", "please", "love", "like", "hate", "easy",
    "hard", "helpful", "useful", "works", "working", "download",
    "update", "quiz", "teacher", "student", "class", "login",
}
# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
def normalize_datetime(value: Any, *, from_google_play: bool = False) -> Optional[pd.Timestamp]:
    """Simpan timestamp dalam WIB. Timestamp snapshot tanpa offset sudah dibaca sebagai WIB."""
    if value is None or pd.isna(value):
        return None
    try:
        # google-play-scraper membuat datetime lokal host dari Unix timestamp.
        if from_google_play and isinstance(value, datetime) and value.tzinfo is None:
            value = value.astimezone(RESEARCH_TIMEZONE)
        timestamp = pd.to_datetime(value, errors="coerce")
        if pd.isna(timestamp):
            return None
        if timestamp.tzinfo is not None:
            timestamp = timestamp.tz_convert(RESEARCH_TIMEZONE).tz_localize(None)
        return timestamp
    except (TypeError, ValueError, OverflowError):
        return None
def normalize_content(text: Any) -> str:
    """Normalisasi whitespace pada konten ulasan."""
    if pd.isna(text):
        return ""
    return " ".join(
        str(text)
        .replace("\r", " ")
        .replace("\n", " ")
        .split()
    )
def content_key(text: Any) -> str:
    """
    Membuat kunci konten untuk mendeteksi ulasan yang sama.
    Casefold digunakan agar perbedaan huruf besar/kecil tidak dianggap
    sebagai ulasan yang berbeda.
    """
    return (
        normalize_content(str(text).replace("\u200b", "") if not pd.isna(text) else "")
        .casefold()
    )
def stable_review_id(review: dict[str, Any]) -> str:
    """
    Mengambil reviewId asli.
    Jika reviewId tidak tersedia, digunakan id alternatif atau hash
    sebagai fallback.
    """
    review_id = str(review.get("reviewId") or "").strip()
    if review_id:
        return review_id
    alternative_id = str(review.get("id") or "").strip()
    if alternative_id:
        return alternative_id
    payload = "|".join(
        [
            str(review.get("userName") or ""),
            str(review.get("content") or ""),
            str(review.get("at") or ""),
            str(review.get("score", review.get("rating", "")) or ""),
        ]
    )
    digest = hashlib.sha256(
        payload.encode("utf-8", errors="ignore")
    ).hexdigest()
    return f"fallback_{digest}"
# ============================================================================
# LANGUAGE DETECTION
# ============================================================================
def detect_indonesian(text: str) -> tuple[bool, str, float]:
    """
    Menentukan apakah review layak dianggap berbahasa Indonesia.
    Review campuran tidak langsung dibuang kecuali cukup kuat terdeteksi
    sebagai bahasa Inggris.
    """
    text = normalize_content(text).lower()
    if not text:
        return False, "empty", 0.0
    words = text.split()
    # Deteksi probabilistik untuk teks yang cukup panjang.
    if LANGDETECT_AVAILABLE and len(words) >= LANGUAGE_MIN_WORDS:
        try:
            results = detect_langs(text)
            if results:
                top = results[0]
                language = str(top.lang)
                probability = float(top.prob)
                if language == "id":
                    return True, "id", probability
                if (
                    language == "en"
                    and probability >= ENGLISH_REJECT_PROBABILITY
                ):
                    return False, "en", probability
        except Exception:
            pass
    # Fallback berbasis kosakata.
    word_set = set(words)
    id_score = len(word_set & INDONESIAN_HINTS)
    en_score = len(word_set & ENGLISH_HINTS)
    if en_score >= 2 and en_score > id_score:
        return False, "en_heuristic", 0.80
    return True, "id_or_mixed", 0.0
# ============================================================================
# GOOGLE PLAY API
# ============================================================================
def fetch_batch(
    continuation_token=None,
    filter_score_with: Optional[int] = None,
    *,
    metrics: Optional[dict[str, Any]] = None,
):
    """Mengambil satu batch review dengan retry dan exponential backoff."""
    if reviews is None:
        raise RuntimeError("Pasang google-play-scraper untuk mengambil data Google Play.")
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            kwargs = {
                "lang": LANGUAGE,
                "country": COUNTRY,
                "sort": Sort.NEWEST,
                "count": BATCH_SIZE,
                "continuation_token": continuation_token,
            }
            if filter_score_with is not None:
                kwargs["filter_score_with"] = filter_score_with
            result, token = reviews(
                PACKAGE_NAME,
                **kwargs,
            )
            return result or [], token
        except Exception as exc:
            last_error = exc
            print(
                f"    [RETRY {attempt}/{MAX_RETRIES}] "
                f"{type(exc).__name__}: {exc}"
            )
            if attempt < MAX_RETRIES:
                if metrics is not None:
                    metrics["retries"] += 1
                delay = RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
                time.sleep(delay)
    raise RuntimeError(
        f"Gagal mengambil batch setelah {MAX_RETRIES} percobaan: "
        f"{last_error}"
    )
def collect_pass(
    filter_score_with: Optional[int] = None,
    pass_name: str = "GLOBAL",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Menjalankan satu pass pagination Google Play.
    Pagination dihentikan hanya jika:
    - batch kosong,
    - continuation token habis, atau
    - safety limit batch tercapai jika MAX_BATCHES_PER_PASS diaktifkan.
    PENTING:
    Filter tanggal TIDAK dilakukan di dalam pagination. Seluruh review
    yang tersedia dikumpulkan terlebih dahulu, kemudian validasi bahasa
    Indonesia dan filter periode dilakukan pada tahap berikutnya.
    """
    collected: list[dict[str, Any]] = []
    token = None
    batch_count = 0
    stop_reason = "max_batches"
    metrics = {"retries": 0}
    progress = tqdm(
        total=MAX_BATCHES_PER_PASS,
        desc=f"{pass_name:>12}",
        unit=" batch",
        leave=True,
    )
    try:
        while MAX_BATCHES_PER_PASS is None or batch_count < MAX_BATCHES_PER_PASS:
            batch_count += 1
            batch, next_token = fetch_batch(
                continuation_token=token,
                filter_score_with=filter_score_with,
                metrics=metrics,
            )
            if not batch:
                stop_reason = "empty_batch"
                break
            batch_dates = []
            for review in batch:
                collected.append({**review, "pass_name": pass_name, "batch": batch_count})
                review_date = normalize_datetime(review.get("at"), from_google_play=True)
                if review_date is not None:
                    batch_dates.append(review_date)
            progress.update(1)
            progress.set_postfix(
                collected=f"{len(collected):,}",
                oldest=(
                    min(batch_dates).strftime("%Y-%m-%d")
                    if batch_dates
                    else "N/A"
                ),
            )
            # JANGAN menghentikan pagination berdasarkan tanggal.
            # Seluruh data dikumpulkan terlebih dahulu. Filter tanggal
            # dilakukan setelah validasi bahasa Indonesia selesai.
            if not next_token:
                stop_reason = "no_continuation_token"
                break
            token = next_token
            time.sleep(REQUEST_DELAY_SECONDS)
    finally:
        progress.close()
    dates = [
        normalize_datetime(review.get("at"), from_google_play=True)
        for review in collected
    ]
    dates = [date for date in dates if date is not None]
    metadata = {
        "pass_name": pass_name,
        "filter_score_with": filter_score_with,
        "batches": batch_count,
        "reviews": len(collected),
        "stop_reason": stop_reason,
        "oldest_date": min(dates).strftime("%Y-%m-%d") if dates else None,
        "newest_date": max(dates).strftime("%Y-%m-%d") if dates else None,
        **metrics,
    }
    return collected, metadata
# ============================================================================
# DATAFRAME CONVERSION
# ============================================================================
def reviews_to_dataframe(
    collected: list[dict[str, Any]],
    *,
    valid_ratings_only: bool = True,
) -> pd.DataFrame:
    """Mengubah hasil scraping menjadi DataFrame."""
    rows = []
    scraped_at = datetime.now(timezone.utc).replace(tzinfo=None)
    for review in collected:
        score = review.get(
            "score",
            review.get("rating", 0),
        )
        rows.append(
            {
                "reviewId": stable_review_id(review),
                "userName": review.get(
                    "userName",
                    review.get("reviewerName", ""),
                ),
                "content": normalize_content(
                    review.get("content", "")
                ),
                "rating": score,
                "thumbsUpCount": review.get(
                    "thumbsUpCount",
                    0,
                ),
                "at": normalize_datetime(review.get("at"), from_google_play=True),
                "appVersion": review.get(
                    "appVersion",
                    review.get("reviewCreatedVersion", ""),
                ),
                "replyContent": review.get(
                    "replyContent",
                    review.get("replyText", ""),
                ),
                "repliedAt": normalize_datetime(
                    review.get("repliedAt"), from_google_play=True,
                ),
                "platform": "Google Play Store",
                "packageName": PACKAGE_NAME,
                "language_source": LANGUAGE,
                "scraped_at": scraped_at,
                "pass_name": review.get("pass_name"),
                "batch": review.get("batch"),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["at"] = pd.to_datetime(
        df["at"],
        errors="coerce",
    )
    df["rating"] = pd.to_numeric(
        df["rating"],
        errors="coerce",
    )
    # Rating Google Play harus 1-5.
    if valid_ratings_only:
        df = df[df["rating"].isin(RATINGS)].copy()
    return df.reset_index(drop=True)
# ============================================================================
# LANGUAGE FILTER
# ============================================================================
def filter_indonesian_reviews(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Mempertahankan review yang terdeteksi sebagai bahasa Indonesia.
    Audit bahasa dikembalikan terpisah.
    """
    if df.empty:
        valid = df.assign(language_detected="", language_confidence=0.0, language_keep=False)
        return valid, valid.copy()
    audit_rows = []
    for index, content in df["content"].items():
        # Konten kosong tidak dapat dideteksi bahasanya. Catat dan tangani
        # setelah filter periode agar alasan eksklusi sesuai urutan seleksi.
        if content_key(content):
            keep, detected, confidence = detect_indonesian(content)
        else:
            keep, detected, confidence = True, "empty", 0.0
        audit_rows.append(
            {
                "_index": index,
                "language_detected": detected,
                "language_confidence": confidence,
                "language_keep": keep,
            }
        )
    audit = pd.DataFrame(audit_rows).set_index("_index")
    result = df.join(audit, how="left")
    valid = result[result["language_keep"]].copy()
    invalid = result[~result["language_keep"]].copy()
    return valid, invalid
# ============================================================================
# PERIOD FILTER
# ============================================================================
def filter_research_period(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Filter tanggal penelitian.
    Periode:
    01/01/2024 <= tanggal < 01/07/2026 (WIB)
    """
    if df.empty:
        return df.copy()
    dates = pd.to_datetime(df["at"].map(normalize_datetime))
    mask = (
        dates.notna()
        & (dates >= START_DATE)
        & (dates < END_DATE_EXCLUSIVE)
    )
    return df.loc[mask].copy()
# ============================================================================
# DUPLICATE REMOVAL
# ============================================================================
def remove_duplicate_reviews(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Hapus teks mentah kosong dan teks yang sama setelah normalisasi
    whitespace dan casefold. Pertahankan baris pertama dalam urutan input.
    """
    result, details = deduplicate_with_details(df.reset_index(drop=True))
    return result.reset_index(drop=True), {
        "duplicate_content_removed": int(details["status"].eq("DROP_DUPLICATE_CONTENT").sum()),
        "empty_content_removed": int(details["status"].eq("DROP_EMPTY_CONTENT").sum()),
    }


def deduplicate_with_details(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pertahankan indeks sumber agar dua baris dengan reviewId sama dapat dibedakan."""
    details = pd.DataFrame(index=df.index, columns=[
        "status", "reason", "matched_reviewId", "matched_source_row",
    ])
    if df.empty:
        return df.copy(), details

    keys = df["content"].map(content_key)
    empty = keys.eq("")
    details.loc[empty, ["status", "reason"]] = [
        "DROP_EMPTY_CONTENT", "Konten mentah kosong",
    ]
    keys = keys.loc[~empty]
    duplicates = keys.duplicated(keep="first")
    first_rows = pd.Series(keys.index, index=keys.to_numpy()).loc[~duplicates.to_numpy()]
    matched = keys[duplicates].map(first_rows)
    details.loc[matched.index, ["status", "reason"]] = [
        "DROP_DUPLICATE_CONTENT", "Teks mentah sama setelah normalisasi",
    ]
    details.loc[matched.index, "matched_reviewId"] = df.loc[matched, "reviewId"].to_numpy()
    details.loc[matched.index, "matched_source_row"] = matched + 1
    return df.loc[keys.index[~duplicates]].copy(), details


# ============================================================================
# FINAL COLUMN SELECTION
# ============================================================================
def select_final_columns(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Menyiapkan struktur data akhir penelitian.
    reviewId tetap disimpan sebagai kunci teknis.
    """
    if df.empty:
        return pd.DataFrame(columns=FINAL_OUTPUT_COLUMNS)
    result = df.copy()
    result["tanggal"] = pd.to_datetime(result[RAW_DATE_COLUMN].map(normalize_datetime)).dt.strftime("%Y-%m-%d")
    return result[FINAL_OUTPUT_COLUMNS].reset_index(drop=True)
# ============================================================================
# AUDIT
# ============================================================================
def selection_summary(audit, stages):
    counts = audit["status"].value_counts()
    remaining = len(audit)
    rows = []
    for status in SELECTION_STAGES:
        if status in stages:
            removed = int(counts.get(status, 0))
            rows.append({"tahap": SELECTION_STAGES[status][0], "status": status, "masuk": remaining,
                         "dikeluarkan": removed, "tersisa": remaining - removed})
            remaining -= removed
    if remaining != counts.get("KEEP_FINAL", 0):
        raise ValueError("Jumlah baris audit scraping tidak cocok dengan kategori seleksi.")
    return pd.DataFrame(rows)


def save_selection_audit(df_all, df_language, df_period, *, output_dir=DATA_DIR, invalid_rating=None):
    """Catat keputusan berdasarkan posisi baris sebelum indeks direset."""
    _, details = deduplicate_with_details(df_period)
    columns = ["reviewId", "at", "rating", "content", "appVersion"]
    columns.extend(column for column in ("pass_name", "batch", "language_detected", "language_confidence")
                   if column in df_all)
    audit = df_all[columns].join(details)
    audit.insert(0, "source_row", audit.index + 1)
    audit.loc[~audit.index.isin(df_language.index), ["status", "reason"]] = [
        "DROP_LANGUAGE", "Tidak lolos validasi bahasa Indonesia",
    ]
    audit.loc[df_language.index.difference(df_period.index), ["status", "reason"]] = [
        "DROP_PERIOD", "Tanggal di luar periode penelitian atau tidak valid",
    ]
    if invalid_rating is not None:
        audit.loc[invalid_rating.index, ["status", "reason"]] = [
            "DROP_INVALID_RATING", "Rating di luar rentang 1–5 atau tidak valid",
        ]
    audit.loc[audit["status"].isna(), ["status", "reason"]] = [
        "KEEP_FINAL", "Lolos seluruh seleksi scraping",
    ]
    stages = list(SELECTION_STAGES) if invalid_rating is not None else list(SELECTION_STAGES)[2:]
    summary = selection_summary(audit, stages)
    audit.to_csv(output_dir / OUTPUT_AUDIT.name, index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / OUTPUT_SELECTION_SUMMARY.name, index=False, encoding="utf-8-sig")
    export_selections(audit, output_dir, "scraping", SELECTION_STAGES, available=stages)
    return summary


# ============================================================================
# SNAPSHOT DAN OUTPUT
# ============================================================================
def print_section(title: str) -> None:
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


def print_field(label: str, value: Any, width: int = 24) -> None:
    print(f"{label:<{width}} : {value}")


def print_scraping_header(start: Any, end: Any, *, live: bool = False) -> None:
    print_section("WAYGROUND / QUIZIZZ GOOGLE PLAY REVIEW SCRAPER")
    print_field("App", APP_NAME)
    print_field("Package", PACKAGE_NAME)
    print_field("Source", "Google Play Store" if live else "Snapshot lokal")
    print_field("Language", LANGUAGE)
    print_field("Country", COUNTRY)
    print_field("Research period", f"{start} s/d {end} (WIB)")
    if live:
        print_field("Batch size", BATCH_SIZE)
        print_field("Max batch/pass", "Sampai halaman habis" if MAX_BATCHES_PER_PASS is None else MAX_BATCHES_PER_PASS)
        print_field("Langdetect", "AKTIF" if LANGDETECT_AVAILABLE else "TIDAK AKTIF (heuristik kosakata)")
        print_field("Rating fallback", "AKTIF" if ENABLE_RATING_FALLBACK else "TIDAK AKTIF")
    print("=" * 80)


def print_pass_result(entry: dict) -> None:
    print_field(f"Review {entry['pass_name'].lower()} terkumpul", f"{entry['reviews']:,}")
    print_field("Permintaan batch", f"{entry['batches']:,}")
    print_field("Retry", f"{entry['retries']:,}")
    print_field("Stop reason", entry["stop_reason"])
    print_field("Tanggal tertua", entry["oldest_date"] or "–")
    print_field("Tanggal terbaru", entry["newest_date"] or "–")


def print_dataset_stats(title: str, frame: pd.DataFrame, date_column: str) -> None:
    """Tampilkan statistik pada batas setiap tahap seleksi."""
    print_section(title)
    print_field("Total review", f"{len(frame):,}")
    if frame.empty:
        return

    dates = pd.to_datetime(frame[date_column], errors="coerce").dropna()
    if not dates.empty:
        print_field("Rentang tanggal", f"{dates.min().date()} s/d {dates.max().date()} (WIB)")
    words = frame["content"].fillna("").str.split().str.len()
    print_field("Rata-rata kata", f"{words.mean():.1f}")
    print_field("Median kata", f"{words.median():g}")
    ratings = pd.to_numeric(frame["rating"], errors="coerce").value_counts().reindex(RATINGS, fill_value=0)
    print("\nDistribusi rating")
    print(ratings.rename_axis("Rating").rename("Jumlah").to_frame().to_string())
    versions = frame["appVersion"].fillna("").astype(str).str.strip()
    print_field("Versi aplikasi unik", f"{versions[versions.ne('')].nunique():,}")


def print_scraping_report(snapshot, period, final, summary, manifest, output_dir, *, collected=None, replay=False):
    """Tampilkan hasil run baru atau laporan yang dibuka ulang dari audit."""
    path_tag = "[FILE]" if replay else "[SAVED]"
    if collected is not None:
        ratings = pd.to_numeric(collected["rating"], errors="coerce")
        print_dataset_stats("DATA HASIL SCRAPING", collected.loc[ratings.isin(RATINGS)], "at")

    print("\n[STAGE 1] VALIDASI BAHASA INDONESIA")
    print_field("Review Indonesia", f"{len(snapshot):,}")
    excluded = summary.loc[summary["status"].eq("DROP_LANGUAGE"), "dikeluarkan"]
    if not excluded.empty:
        print_field("Review non-Indonesia", f"{excluded.iloc[0]:,}")
    source_tag = "[SOURCE]" if manifest["mode"] == "snapshot" and not replay else path_tag
    print(f"{source_tag} {manifest['source']}")

    coverage = manifest["coverage"]
    print_section("VALIDASI COVERAGE")
    print_field("Target tanggal minimum", manifest["period"]["start"])
    print_field("Target tanggal maksimum", manifest["period"]["end_inclusive"])
    for key, label in (("oldest", "Tanggal minimum raw"), ("newest", "Tanggal maksimum raw")):
        stamp = coverage[key]
        print_field(label, pd.Timestamp(stamp).date() if stamp is not None else "–")
    coverage_ok = coverage["start_date_reached"] and coverage["end_date_reached"]
    print_field("Coverage status", "OK" if coverage_ok else "BELUM LENGKAP")
    pagination = coverage["pagination_complete"]
    if pagination is not None:
        print_field("Pagination selesai", "Ya" if pagination else "Belum")

    print("\n[STAGE 2] FILTER PERIODE PENELITIAN")
    print_dataset_stats("DATA SETELAH FILTER PERIODE", period, "at")
    print(f"{path_tag} {output_dir / OUTPUT_PERIOD.name}")

    counts = manifest["counts"]
    print("\n[STAGE 3] REMOVE DUPLICATE")
    print_field("Duplicate content", f"{counts['duplicate_content_removed']:,}")
    print_field("Konten kosong", f"{counts['empty_content_removed']:,}")
    print_field("Baris tambahan dengan reviewId sama yang dipertahankan",
                f"{counts['surplus_rows_sharing_review_id']:,}")
    print_dataset_stats("DATA SETELAH REMOVE DUPLICATE", final, "tanggal")

    print("\n[STAGE 4] MENYIAPKAN DATA AKHIR")
    print(f"{path_tag} {output_dir / OUTPUT_FINAL.name}")

    print_stage_summary("RINGKASAN SELEKSI SCRAPING", summary)
    print_field("Total dikeluarkan", f"{summary['dikeluarkan'].sum():,}")
    if "DROP_LANGUAGE" not in summary["status"].values:
        print("Riwayat penolakan rating dan bahasa tidak tersedia dari snapshot yang sudah diseleksi.")
    print_section("RINGKASAN HASIL SCRAPING")
    print_field(OUTPUT_RAW.name, f"{len(snapshot):,} review")
    print_field(OUTPUT_PERIOD.name, f"{len(period):,} review")
    print_field(OUTPUT_FINAL.name, f"{len(final):,} review")
    print_field("Raw", manifest["source"])
    for label, path in (("Periode", OUTPUT_PERIOD), ("Final", OUTPUT_FINAL), ("Audit", OUTPUT_AUDIT),
                        ("Ringkasan", OUTPUT_SELECTION_SUMMARY), ("Manifest", OUTPUT_MANIFEST)):
        print_field(label, output_dir / path.name)
    if manifest["mode"] == "google_play":
        print_field("Passes", output_dir / OUTPUT_PASS_AUDIT.name)
    print_field("Data dikeluarkan", selection_folder(output_dir, "scraping"))
    print("=" * 80)


def read_snapshot(path: Path) -> pd.DataFrame:
    """Baca snapshot berbahasa Indonesia dengan isi teks dan ID tetap utuh."""
    frame = pd.read_csv(
        path, encoding="utf-8-sig", keep_default_na=False,
        dtype={"reviewId": str, "content": str, "appVersion": str},
    )
    frame["at"] = pd.to_datetime(frame["at"].map(normalize_datetime))
    return frame


def audit_existing_snapshots(output_dir: Path = DATA_DIR) -> int:
    """Verifikasi output terhadap snapshot sumber dan konfigurasi run."""
    manifest_path = output_dir / OUTPUT_MANIFEST.name
    manifest = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        source = Path(manifest["source"])
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        if source_hash != manifest["source_sha256"]:
            raise ValueError("Checksum snapshot sumber berubah sejak scraping.")
    else:
        source = output_dir / OUTPUT_RAW.name

    snapshot = read_snapshot(source)
    expected_period = filter_research_period(snapshot)
    saved_period = read_snapshot(output_dir / OUTPUT_PERIOD.name)
    # Kolom tambahan seperti rating dan metadata pass tetap ikut diperiksa.
    try:
        pd.testing.assert_frame_equal(
            expected_period.fillna("").reset_index(drop=True),
            saved_period.fillna("").reset_index(drop=True),
            check_dtype=False,
        )
        final, _ = remove_duplicate_reviews(expected_period)
        saved_final = pd.read_csv(
            output_dir / OUTPUT_FINAL.name, encoding="utf-8-sig", keep_default_na=False,
            dtype={"reviewId": str, "content": str, "appVersion": str},
        )
        pd.testing.assert_frame_equal(
            select_final_columns(final).fillna(""), saved_final, check_dtype=False,
        )
    except AssertionError as exc:
        raise ValueError(
            "Snapshot tidak cocok dengan periode atau aturan deduplikasi sekarang. "
            "Buat run baru dengan --rebuild-from-raw dan --output-dir."
        ) from exc
    print(f"Audit snapshot: {len(snapshot):,} sumber -> {len(saved_period):,} periode -> {len(saved_final):,} final")
    if manifest is not None:
        summary = pd.read_csv(output_dir / OUTPUT_SELECTION_SUMMARY.name)
        audit = pd.read_csv(output_dir / OUTPUT_AUDIT.name, encoding="utf-8-sig", keep_default_na=False,
                            dtype={column: str for column in ("reviewId", "matched_reviewId", "content", "appVersion")})
        allowed = list(SELECTION_STAGES) if manifest["mode"] == "google_play" else list(SELECTION_STAGES)[2:]
        try:
            pd.testing.assert_frame_equal(selection_summary(audit, allowed), summary, check_dtype=False)
            kept = audit.loc[audit["status"].eq("KEEP_FINAL")]
            pd.testing.assert_frame_equal(select_final_columns(kept).fillna(""), saved_final, check_dtype=False)
            if len(audit) != manifest["counts"]["collected"]:
                raise ValueError("Jumlah baris audit scraping berbeda dari manifest.")
        except AssertionError as exc:
            raise ValueError("Audit scraping berbeda dari ringkasan seleksi atau data final.") from exc
        export_selections(audit, output_dir, "scraping", SELECTION_STAGES, available=allowed)
        collected = None
        print_scraping_header(manifest['period']['start'], manifest['period']['end_inclusive'])
        if manifest["mode"] == "google_play":
            collected = audit
            passes = pd.read_csv(output_dir / OUTPUT_PASS_AUDIT.name).to_dict("records")
            for index, entry in enumerate(passes, start=1):
                print(f"\n[PASS {index}] SCRAPING {entry['pass_name']}")
                print_pass_result(entry)
        print_scraping_report(snapshot, saved_period, saved_final, summary, manifest, output_dir,
                              collected=collected, replay=True)
    else:
        summary = save_selection_audit(snapshot, snapshot, expected_period, output_dir=output_dir)
        print_stage_summary("RINGKASAN SELEKSI SNAPSHOT", summary)
        print_field("Data dikeluarkan", selection_folder(output_dir, "scraping"))
    return 0


def write_scraping_outputs(
    snapshot: pd.DataFrame, output_dir: Path, source: Path, *,
    collected: Optional[pd.DataFrame] = None, invalid_rating: Optional[pd.DataFrame] = None,
    pass_metadata: Optional[list[dict[str, Any]]] = None,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    period = filter_research_period(snapshot)
    deduped, counts = remove_duplicate_reviews(period)
    final = select_final_columns(deduped)
    period.to_csv(output_dir / OUTPUT_PERIOD.name, index=False, encoding="utf-8-sig")
    final.to_csv(output_dir / OUTPUT_FINAL.name, index=False, encoding="utf-8-sig")
    summary = save_selection_audit(
        snapshot if collected is None else collected, snapshot, period,
        output_dir=output_dir, invalid_rating=invalid_rating,
    )
    if pass_metadata is not None:
        pd.DataFrame(pass_metadata).to_csv(
            output_dir / OUTPUT_PASS_AUDIT.name, index=False, encoding="utf-8-sig",
        )

    dates = pd.to_datetime(snapshot["at"]).dropna()
    oldest = dates.min() if len(dates) else None
    newest = dates.max() if len(dates) else None
    start_covered = oldest is not None and oldest.normalize() <= START_DATE
    end_covered = newest is not None and newest.normalize() >= END_DATE_INCLUSIVE.normalize()
    pagination_complete = (
        all(item["stop_reason"] in {"empty_batch", "no_continuation_token"} for item in pass_metadata)
        if pass_metadata is not None else None
    )
    manifest = {
        "created_at": datetime.now(RESEARCH_TIMEZONE).isoformat(),
        "app": APP_NAME,
        "package": PACKAGE_NAME,
        "locale": {"lang": LANGUAGE, "country": COUNTRY},
        "mode": "snapshot" if pass_metadata is None else "google_play",
        "source": str(source.resolve()),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "region_timezone": "Asia/Jakarta",
        "period": {"start": START_DATE.date().isoformat(), "end_inclusive": END_DATE_INCLUSIVE.date().isoformat()},
        "coverage": {
            "oldest": oldest, "newest": newest,
            "start_date_reached": start_covered, "end_date_reached": end_covered,
            "pagination_complete": pagination_complete,
        },
        "counts": {
            "collected": len(snapshot if collected is None else collected),
            "language_snapshot": len(snapshot), "in_period": len(period),
            **counts, "output": len(final),
            "surplus_rows_sharing_review_id": int(final["reviewId"].duplicated().sum()),
        },
    }
    (output_dir / OUTPUT_MANIFEST.name).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8",
    )
    print_scraping_report(snapshot, period, final, summary, manifest, output_dir, collected=collected)
    if (REQUIRE_START_DATE_COVERAGE and not start_covered) or not end_covered or pagination_complete is False:
        print("Cakupan scraping belum lengkap. Lihat scraping_manifest.json sebelum memakai hasilnya.")
        return 2
    return 0


def rebuild_from_raw(input_path: Path = OUTPUT_RAW, output_dir: Path = DATA_DIR) -> int:
    """Bangun ulang dataset dan audit dari snapshot bahasa yang sudah tersedia."""
    snapshot = read_snapshot(input_path)
    return write_scraping_outputs(snapshot, output_dir, input_path)


def main(output_dir: Path = DATA_DIR) -> int:
    """Kumpulkan seluruh halaman yang tersedia lalu jalankan seleksi penelitian."""
    print_scraping_header(START_DATE.date(), END_DATE_INCLUSIVE.date(), live=True)
    print("\n[PASS 1] SCRAPING GLOBAL")
    collected, global_meta = collect_pass()
    print_pass_result(global_meta)
    pass_metadata = [global_meta]
    global_oldest = global_meta["oldest_date"]
    if ENABLE_RATING_FALLBACK and (global_oldest is None or pd.Timestamp(global_oldest) > START_DATE):
        for pass_number, rating in enumerate(RATINGS, start=2):
            print(f"\n[PASS {pass_number}] SCRAPING RATING {rating}")
            rating_reviews, metadata = collect_pass(filter_score_with=rating, pass_name=f"RATING {rating}")
            collected.extend(rating_reviews)
            pass_metadata.append(metadata)
            print_pass_result(metadata)

    df_all = reviews_to_dataframe(collected, valid_ratings_only=False)
    if df_all.empty:
        print("Tidak ada ulasan yang berhasil dikumpulkan.")
        return 1
    valid_rating = df_all["rating"].isin(RATINGS)
    snapshot, rejected_language = filter_indonesian_reviews(df_all.loc[valid_rating])
    language_columns = ["language_detected", "language_confidence"]
    language_audit = pd.concat([snapshot[language_columns], rejected_language[language_columns]])
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / OUTPUT_RAW.name
    snapshot.to_csv(raw_path, index=False, encoding="utf-8-sig")
    return write_scraping_outputs(
        snapshot, output_dir, raw_path,
        collected=df_all.join(language_audit), invalid_rating=df_all.loc[~valid_rating], pass_metadata=pass_metadata,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scraper Google Play Wayground (Quizizz).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--rebuild-from-raw", action="store_true",
        help="Bangun ulang dataset dari snapshot bahasa lokal tanpa jaringan.",
    )
    mode.add_argument(
        "--audit-existing", action="store_true",
        help="Verifikasi artefak scraping yang tersimpan.",
    )
    parser.add_argument("--input", type=Path, default=OUTPUT_RAW, help="Snapshot untuk --rebuild-from-raw.")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR, help="Lokasi artefak scraping.")
    args = parser.parse_args()
    if args.audit_existing:
        raise SystemExit(audit_existing_snapshots(args.output_dir))
    if args.rebuild_from_raw:
        raise SystemExit(rebuild_from_raw(args.input, args.output_dir))
    raise SystemExit(main(args.output_dir))
