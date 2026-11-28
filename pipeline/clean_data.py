"""Validasi dan deduplikasi teks sesudah preprocessing."""
from __future__ import annotations

import argparse
import sys
import unicodedata
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.dataset_io import detect_delimiter
from shared.selection_reports import export_selections, print_stage_summary

OUTPUT_DIR = PROJECT_ROOT / "data" / "pipeline_output"
DEFAULT_INPUT = OUTPUT_DIR / "stage2_preprocessed_all.csv"
DEFAULT_OUTPUT = OUTPUT_DIR / "stage2_preprocessed_new.csv"
DEFAULT_AUDIT = OUTPUT_DIR / "stage2_audit_cleaning.csv"
CLEANING_SUMMARY = "stage2_ringkasan_cleaning.csv"
CLEANING_STAGES = {
    "DROP_EMPTY_AFTER_PREPROCESSING": ("Teks hasil preprocessing kosong", "01_teks_kosong.csv"),
    "DROP_DUPLICATE_PROCESSED_TEXT": ("Duplikat teks hasil preprocessing", "02_duplikat_teks.csv"),
}


def clean_with_details(
    df: pd.DataFrame, text_col: str = "processed_text", id_col: str = "reviewId",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pertahankan kemunculan pertama dari setiap teks hasil preprocessing."""
    if text_col not in df:
        raise KeyError(f"Kolom '{text_col}' diperlukan untuk cleaning setelah preprocessing.")

    rows = df.reset_index(drop=True)
    keys = rows[text_col].fillna("").map(
        lambda text: " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())
    )
    audit = rows.copy()
    audit.insert(0, "source_row", range(1, len(rows) + 1))
    audit["status"] = "KEEP_CLEANED"
    audit["reason"] = "Lolos cleaning"
    audit["matched_source_row"] = pd.Series(pd.NA, index=rows.index, dtype="Int64")
    if id_col in rows:
        audit["matched_reviewId"] = pd.Series(pd.NA, index=rows.index, dtype="object")

    empty = keys.eq("")
    audit.loc[empty, ["status", "reason"]] = ["DROP_EMPTY_AFTER_PREPROCESSING", "Teks hasil preprocessing kosong"]
    keys = keys.loc[~empty]
    duplicates = keys.duplicated(keep="first")
    first_rows = pd.Series(keys.index, index=keys.to_numpy()).loc[~duplicates.to_numpy()]
    matched = keys[duplicates].map(first_rows)
    audit.loc[matched.index, ["status", "reason"]] = [
        "DROP_DUPLICATE_PROCESSED_TEXT", "Teks sama dengan baris sebelumnya setelah preprocessing",
    ]
    audit.loc[matched.index, "matched_source_row"] = (matched + 1).to_numpy()
    if id_col in rows:
        audit.loc[matched.index, "matched_reviewId"] = rows.loc[matched, id_col].to_numpy()
    return rows.loc[keys.index[~duplicates]].reset_index(drop=True), audit


def cleaning_summary(audit: pd.DataFrame) -> pd.DataFrame:
    remaining = len(audit)
    summary = []
    for status, (stage, _) in CLEANING_STAGES.items():
        removed = int(audit["status"].eq(status).sum())
        summary.append({"tahap": stage, "masuk": remaining, "dikeluarkan": removed, "tersisa": remaining - removed})
        remaining -= removed
    return pd.DataFrame(summary)


def report_cleaning(output_dir, audit, audit_path=None):
    audit_path = audit_path or output_dir / DEFAULT_AUDIT.name
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(audit_path, index=False, encoding="utf-8-sig", sep=";")
    summary = cleaning_summary(audit)
    summary.to_csv(output_dir / CLEANING_SUMMARY, index=False, encoding="utf-8-sig", sep=";")
    folder = export_selections(audit, output_dir, "cleaning", CLEANING_STAGES)
    print_stage_summary("RINGKASAN SELEKSI CLEANING", summary)
    print(f"Total dikeluarkan: {summary['dikeluarkan'].sum():,}")
    print(f"Data dikeluarkan: {folder}")


def clean_dataset(df, text_col="processed_text", id_col="reviewId"):
    """API ringkas yang mengembalikan data dan ringkasan teks."""
    cleaned, audit = clean_with_details(df, text_col, id_col)
    return cleaned, cleaning_summary(audit).to_string(index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--audit", type=Path, help="Lokasi audit lengkap. Default mengikuti folder output.")
    args = parser.parse_args()
    df = pd.read_csv(
        args.input, sep=detect_delimiter(args.input), encoding="utf-8-sig", keep_default_na=False,
        dtype={"reviewId": str, "content": str, "processed_text": str, "appVersion": str},
    )
    cleaned, audit = clean_with_details(df)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(args.output, index=False, encoding="utf-8-sig", sep=";")
    report_cleaning(args.output.parent, audit, args.audit)
    print(f"Hasil cleaning: {args.output.resolve()}")


if __name__ == "__main__":
    main()
