"""
Upload Service
==============
Validasi file uji (CSV/TSV) secara terpusat.

Modul ini adalah SATU-SATUNYA tempat mendefinisikan:
  * ekstensi file uji yang didukung,
  * batas jumlah baris,
  * deteksi delimiter,
  * deteksi kolom ulasan (wajib) dan kolom label aktual (opsional),
  * validasi nilai label aktual terhadap kelas yang didukung.

Backend/app.py dan backend/api/analysis.py sama-sama memakai modul ini
sehingga validasi file uji identik di seluruh endpoint.

Aturan metodologi (metodologi_final.md Bab 15 & 19):
  - Website hanya menguji model final; tidak ada training di jalur ini.
  - Label aktual bersifat opsional. Jika ada, nilainya harus peta ke salah
    satu dari tiga kelas riset (positif / netral / negatif).
  - Nilai label yang tidak dikenal harus ditolak dengan pesan jelas, bukan
    diam-diam diabaikan.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

from shared.labels import CANONICAL_CLASSES, normalize_label

# Kolom ulasan yang dikenali pada file uji pengguna.
POSSIBLE_CONTENT_COLUMNS = [
    "content", "text", "review", "ulasan", "komentar", "teks",
    "processed_text", "ulasan asli",
]

# Kolom label aktual yang dikenali pada file uji pengguna.
POSSIBLE_LABEL_COLUMNS = [
    "sentiment_label_final", "sentiment_label", "sentiment", "label",
    "label_sentimen", "kelas", "class", "target",
]

# Ekstensi file uji yang didukung (CSV dan TSV).
ALLOWED_UPLOAD_EXTENSIONS = {"csv", "tsv", "txt"}

# Batas jumlah baris per file uji.
MAX_UPLOAD_ROWS = 20000


class UploadValidationError(ValueError):
    """Kesalahan validasi file uji yang aman untuk ditampilkan ke pengguna."""

    def __init__(self, message: str, **extra):
        super().__init__(message)
        self.message = message
        self.extra = extra


def allowed_file(filename: Optional[str]) -> bool:
    """True jika ekstensi file uji didukung."""
    if not filename or "." not in filename:
        return False
    return filename.rsplit(".", 1)[1].lower() in ALLOWED_UPLOAD_EXTENSIONS


def detect_delimiter(path: Path) -> str:
    """Deteksi delimiter file CSV/TSV berdasarkan isi file."""
    sample = Path(path).read_text(encoding="utf-8-sig", errors="replace")[:20000]
    counts = {sep: sample.count(sep) for sep in (",", ";", "\t")}
    best = max(counts, key=counts.get)
    if counts[best] == 0:
        return ","
    return best


def read_uploaded_dataframe(path: Path) -> pd.DataFrame:
    """
    Baca file uji dengan fallback encoding (utf-8-sig lalu latin-1).

    Semua kolom dibaca sebagai string supaya label tidak terkonversi
    menjadi angka (mis. label "1" menjadi integer 1).
    """
    separator = detect_delimiter(path)
    try:
        return pd.read_csv(
            path,
            sep=separator,
            encoding="utf-8-sig",
            engine="python",
            dtype=str,
            keep_default_na=False,
        )
    except UnicodeDecodeError:
        return pd.read_csv(
            path,
            sep=detect_delimiter(path),
            encoding="latin-1",
            engine="python",
            dtype=str,
            keep_default_na=False,
        )


def find_content_column(df: pd.DataFrame) -> Optional[str]:
    """Cari kolom yang memuat teks ulasan."""
    for col in df.columns:
        if str(col).strip().lower() in POSSIBLE_CONTENT_COLUMNS:
            return col
    return None


def find_label_column(df: pd.DataFrame) -> Optional[str]:
    """Cari kolom yang memuat label aktual (opsional)."""
    for col in df.columns:
        if str(col).strip().lower() in POSSIBLE_LABEL_COLUMNS:
            return col
    return None


def find_unknown_labels(df: pd.DataFrame, label_col: str) -> list[str]:
    """Kumpulkan nilai label yang tidak dipetakan ke kelas riset."""
    unknown: list[str] = []
    seen: set[str] = set()
    for raw in df[label_col]:
        value = normalize_label(raw)
        if value is None:
            continue
        if value not in CANONICAL_CLASSES and value not in seen:
            seen.add(value)
            unknown.append(value)
    return sorted(unknown)


def validate_upload(
    df: pd.DataFrame,
    *,
    content_column: str | None = None,
    label_column: str | None = None,
) -> Tuple[str, Optional[str], bool]:
    """
    Validasi struktur file uji.

    Returns:
        (content_column, label_column_or_None, has_actual_labels)

    Raises:
        UploadValidationError: bila file tidak memenuhi syarat.
    """
    if df is None or df.empty:
        raise UploadValidationError("File kosong atau tidak memiliki data.")

    if len(df) > MAX_UPLOAD_ROWS:
        raise UploadValidationError(
            f"Jumlah baris melebihi batas ({MAX_UPLOAD_ROWS}). "
            f"File berisi {len(df)} baris."
        )

    content_col = content_column or find_content_column(df)
    if content_column and content_column not in df:
        raise UploadValidationError("Kolom ulasan pilihan tidak ditemukan.")
    if not content_col:
        raise UploadValidationError(
            "Kolom ulasan tidak ditemukan. File harus memiliki satu dari kolom: "
            + ", ".join(POSSIBLE_CONTENT_COLUMNS),
            columns=list(df.columns),
        )

    label_col = None if label_column == "__none__" else label_column or find_label_column(df)
    if label_col is not None and (label_col not in df or label_col == content_col):
        raise UploadValidationError("Pilih kolom label yang berbeda dari kolom ulasan.")
    has_labels = label_col is not None

    if has_labels:
        unknown = find_unknown_labels(df, label_col)
        if unknown:
            raise UploadValidationError(
                "Kolom label berisi nilai yang tidak dikenal: "
                + ", ".join(unknown)
                + ". Label yang didukung: "
                + ", ".join(CANONICAL_CLASSES)
                + ".",
                label_column=label_col,
                unknown_labels=unknown,
            )

    return content_col, label_col, has_labels


def count_rows(df: pd.DataFrame, content_col: str, label_col: Optional[str]) -> dict:
    """
    Hitung jumlah baris valid / dilewati pada file uji.

    Baris dengan ulasan kosong dilewati. Baris dengan label kosong (bila
    kolom label tersedia) tetap diproses sebagai prediksi tanpa pembanding.
    """
    saved = 0
    skipped_empty = 0
    skipped_no_label = 0

    for _, row in df.iterrows():
        content = str(row[content_col]) if pd.notna(row.get(content_col)) else ""
        if not content.strip():
            skipped_empty += 1
            continue
        if label_col is not None and normalize_label(row.get(label_col)) is None:
            skipped_no_label += 1
        saved += 1

    return {
        "rows_saved": saved,
        "rows_skipped_empty": skipped_empty,
        "rows_skipped_without_label": skipped_no_label,
    }


__all__ = [
    "ALLOWED_UPLOAD_EXTENSIONS",
    "MAX_UPLOAD_ROWS",
    "POSSIBLE_CONTENT_COLUMNS",
    "POSSIBLE_LABEL_COLUMNS",
    "UploadValidationError",
    "allowed_file",
    "count_rows",
    "detect_delimiter",
    "find_content_column",
    "find_label_column",
    "find_unknown_labels",
    "read_uploaded_dataframe",
    "validate_upload",
]
