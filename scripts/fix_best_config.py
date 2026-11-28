"""Synchronize best_config.json with the locked Wayground Experiment 3-7 results.

Run from the project root with:
    python scripts/fix_best_config.py

A timestamped backup is created before the file is updated.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "output" / "experiments" / "best_config.json"

LOCKED_VALUES: dict[str, Any] = {
    "split": {
        "train_size": 0.80,
        "test_size": 0.20,
        "random_state": 42,
        "stratify": True,
    },
    "model": {
        "tfidf": {
            "max_features": 3000,
            "ngram_range": [1, 2],
            "sublinear_tf": True,
            "min_df": 1,
            "max_df": 0.9,
        },
        "svm": {
            "kernel": "linear",
            "C": 10.0,
            "gamma": "scale",
            "class_weight": None,
        },
        "imbalance": {"method": "none"},
        "multiclass": {"strategy": "ovo"},
    },
    "evaluation": {"holdout_test_used_for_selection": False},
}


def merge_locked_values(target: dict[str, Any], patch: dict[str, Any], prefix: str = "") -> None:
    for key, value in patch.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            existing = target.get(key)
            if existing is None:
                target[key] = {}
                existing = target[key]
            if not isinstance(existing, dict):
                raise TypeError(f"Field konfigurasi {path!r} harus berupa objek JSON.")
            merge_locked_values(existing, value, path)
        else:
            target[key] = value


def main() -> None:
    print("=" * 80)
    print("SYNC BEST CONFIG - WAYGROUND EXPERIMENTS 3-7")
    print("=" * 80)
    print(f"Config: {CONFIG_PATH}")

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"File konfigurasi tidak ditemukan: {CONFIG_PATH}")

    with CONFIG_PATH.open("r", encoding="utf-8-sig") as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ValueError("best_config.json harus berisi objek JSON.")

    required_sections = ("split", "model", "evaluation")
    for section in required_sections:
        if section in config and not isinstance(config[section], dict):
            raise TypeError(f"Bagian {section!r} harus berupa objek JSON.")

    backup_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = CONFIG_PATH.with_name(f"best_config.backup_{backup_stamp}.json")
    shutil.copy2(CONFIG_PATH, backup_path)
    print(f"Backup: {backup_path}")

    merge_locked_values(config, LOCKED_VALUES)
    with CONFIG_PATH.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
        f.write("\n")

    # Read back and verify the exact values the training script consumes.
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        saved = json.load(f)

    checks = {
        "split.train_size": saved["split"]["train_size"] == 0.80,
        "split.test_size": saved["split"]["test_size"] == 0.20,
        "split.random_state": saved["split"]["random_state"] == 42,
        "split.stratify": saved["split"]["stratify"] is True,
        "model.tfidf.max_features": saved["model"]["tfidf"]["max_features"] == 3000,
        "model.tfidf.ngram_range": saved["model"]["tfidf"]["ngram_range"] == [1, 2],
        "model.tfidf.sublinear_tf": saved["model"]["tfidf"]["sublinear_tf"] is True,
        "model.svm.kernel": saved["model"]["svm"]["kernel"] == "linear",
        "model.svm.C": float(saved["model"]["svm"]["C"]) == 10.0,
        "model.imbalance.method": saved["model"]["imbalance"]["method"] == "none",
        "model.multiclass.strategy": saved["model"]["multiclass"]["strategy"] == "ovo",
        "evaluation.holdout_test_used_for_selection": saved["evaluation"]["holdout_test_used_for_selection"] is False,
    }
    failed = [name for name, ok in checks.items() if not ok]
    print("\n[LOCKED CONFIGURATION]")
    print("  Split            : 80:20")
    print("  Random state     : 42")
    print("  TF-IDF features  : 3000")
    print("  TF-IDF n-gram    : (1, 2)")
    print("  Sublinear TF     : True")
    print("  SVM              : Linear, C=10, gamma=scale")
    print("  Class weight     : None")
    print("  Imbalance        : none")
    print("  Multiclass       : OVO")
    print("  Holdout selection: False")
    if failed:
        raise RuntimeError(f"Konfigurasi gagal diverifikasi: {failed}")
    print(f"\n[OK] best_config.json berhasil disinkronkan dan diverifikasi.")
    print("Catatan: perubahan ini menyimpan hasil eksperimen yang sudah Anda tetapkan;")
    print("bukan menjalankan eksperimen baru atau memilih parameter dari holdout.")


if __name__ == "__main__":
    main()
