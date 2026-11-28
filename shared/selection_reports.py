"""Simpan seleksi per tahap dan tampilkan ringkasan jumlah baris."""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def selection_folder(output_dir, process):
    base = Path(output_dir).resolve()
    if base == DATA_DIR / "pipeline_output":
        base = DATA_DIR
    return base / "data_terhapus" / process


def export_selections(audit, output_dir, process, stages, *, column="status", available=None):
    folder = selection_folder(output_dir, process)
    folder.mkdir(parents=True, exist_ok=True)
    available = set(stages) if available is None else set(available)
    included = audit[column].isin(available)
    audit.loc[included].to_csv(folder / "semua.csv", index=False, encoding="utf-8-sig")
    index = []
    for key, (stage, filename) in stages.items():
        selected = audit.loc[audit[column].eq(key) & included]
        selected.to_csv(folder / filename, index=False, encoding="utf-8-sig")
        index.append({
            "tahap": stage, "kode": key, "jumlah": len(selected) if key in available else pd.NA,
            "file": filename, "status_arsip": "Tersedia" if key in available else "Tidak tersedia pada snapshot sumber",
        })
    pd.DataFrame(index).to_csv(folder / "00_indeks_file.csv", index=False, encoding="utf-8-sig")
    return folder


def print_stage_summary(title, summary):
    counts = summary.select_dtypes(include="number").columns
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")
    print(summary.to_string(index=False, formatters={column: "{:,}".format for column in counts}))
