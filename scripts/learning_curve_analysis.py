"""Learning curve konfigurasi final pada development resmi Stage 5."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_oof_generalization import development_folds, evaluate_fold
from scripts.experiments.common import load_development_cohort
from scripts.train_final_model import EXPECTED_CLASSES, build_final_pipeline as build_pipeline
from shared.final_config import (
    BEST_CONFIG_PATH, CV_FOLDS, LABEL_COLUMN, OUTPUT_DIR, RANDOM_STATE, TEXT_COLUMN,
    model_configuration_sha256, verify_best_config_agrees,
)

OUTPUT_PATH = OUTPUT_DIR / "learning_curve_final.json"
TRAIN_SIZES = (0.10, 0.20, 0.40, 0.60, 0.80, 1.00)


def evaluate_learning_curve(development, estimator, fractions=TRAIN_SIZES):
    """Ubah ukuran data latih dengan bagian validasi yang sama pada tiap fold."""
    texts, labels = development[TEXT_COLUMN], development[LABEL_COLUMN]
    folds = development_folds(labels, development)
    results = []
    for fraction in fractions:
        measurements = []
        for fold, (train, validation) in enumerate(folds, start=1):
            selected = train
            if fraction < 1.0:
                selected, _ = train_test_split(
                    train, train_size=fraction, random_state=RANDOM_STATE + fold,
                    stratify=labels.iloc[train],
                )
            if set(labels.iloc[selected]) != set(EXPECTED_CLASSES):
                raise ValueError(f"Data latih {fraction:.0%} pada fold {fold} belum mencakup seluruh kelas.")
            _, _, metrics = evaluate_fold(estimator, texts, labels, selected, validation)
            measurements.append({
                "fold": fold,
                "training_pool_rows": len(train),
                "train_rows": len(selected),
                "validation_rows": len(validation),
                "train_f1_macro": metrics["train_f1_macro"],
                "validation_f1_macro": metrics["f1_macro"],
                "validation_f1_netral": metrics["per_class"]["netral"]["f1-score"],
                "validation_error_rate": 1 - metrics["accuracy"],
                "train_validation_gap": metrics["train_validation_gap"],
            })

        validation_f1 = [row["validation_f1_macro"] for row in measurements]
        gap = float(np.mean([row["train_validation_gap"] for row in measurements]))
        result = {
            "train_fraction_of_fold": fraction,
            "train_samples": round(float(np.mean([row["train_rows"] for row in measurements]))),
            "train_f1_macro": float(np.mean([row["train_f1_macro"] for row in measurements])),
            "cv_f1_mean": float(np.mean(validation_f1)),
            "cv_f1_std": float(np.std(validation_f1)),
            "cv_f1_netral_mean": float(np.mean([row["validation_f1_netral"] for row in measurements])),
            "cv_error_rate_mean": float(np.mean([row["validation_error_rate"] for row in measurements])),
            "train_cv_gap": gap,
            "train_cv_gap_pp": gap * 100,
            "fold_results": measurements,
        }
        results.append(result)
        print(f"  {fraction:>6.0%} | {result['train_samples']:>9,} | {result['train_f1_macro']:>8.4f} | "
              f"{result['cv_f1_mean']:.4f} +/- {result['cv_f1_std']:.4f} | "
              f"{result['cv_f1_netral_mean']:>9.4f} | {result['train_cv_gap_pp']:>7.2f}")
    return results


def main() -> list[dict]:
    lock = verify_best_config_agrees()
    dataset, development_ids, identity, dataset_path = load_development_cohort()
    if lock.get("input_identity") != identity:
        raise ValueError("Identitas dataset atau split pada lock berbeda. Jalankan python -m scripts.lock_final_config.")

    development = dataset.iloc[development_ids]
    configuration = lock["model"]
    print("=" * 72)
    print("LEARNING CURVE ANALYSIS - FINAL LOCKED MODEL")
    print("=" * 72)
    print(f"Dataset       : {dataset_path}")
    print(f"Development   : {len(development):,} | Holdout disisihkan: {identity['holdout_rows']:,}")
    print(f"Konfigurasi   : {BEST_CONFIG_PATH}")
    print(f"TF-IDF        : {configuration['tfidf']}")
    print(f"SVM           : {configuration['svm']}")
    print(f"Multiclass    : {configuration['multiclass']['strategy'].upper()}")
    print(f"Imbalance     : {configuration['imbalance']['method']}")
    print(f"CV            : {CV_FOLDS} fold | seed={RANDOM_STATE}")
    print("\nPorsi setiap bagian latih fold dan rata-rata jumlah ulasan latih")
    print("    Porsi |    Ulasan |  Train F1 |       CV Macro F1 | F1 Netral |  Gap pp")
    results = evaluate_learning_curve(development, build_pipeline())

    final = results[-1]
    sixty = next(row for row in results if row["train_fraction_of_fold"] == 0.60)
    change_pp = (final["cv_f1_mean"] - sixty["cv_f1_mean"]) * 100
    print(f"\nPerubahan Macro F1 CV dari 60% ke 100% data latih per fold: {change_pp:+.2f} pp.")

    report = {
        "experiment": "learning_curve_final",
        "input_identity": identity,
        "configuration": configuration,
        "configuration_source": {
            "path": str(BEST_CONFIG_PATH), "model_configuration_sha256": model_configuration_sha256(),
        },
        "methodology": {
            "cv_folds": CV_FOLDS, "random_state": RANDOM_STATE,
            "training_fraction_basis": "training_pool_per_development_fold",
            "validation_folds_fixed_across_train_sizes": True, "holdout_used": False,
            "tfidf_fit_scope": "selected_training_rows_of_each_fold",
            "gap_definition": "mean_paired_train_validation_macro_f1_difference",
        },
        "dataset": {
            "total_samples": len(dataset), "development_samples": len(development),
            "holdout_samples": identity["holdout_rows"], "holdout_used": False,
        },
        "train_sizes": TRAIN_SIZES,
        "results": results,
        "final_analysis": {
            "final_train_f1_macro": final["train_f1_macro"],
            "final_cv_f1_macro": final["cv_f1_mean"],
            "final_cv_std": final["cv_f1_std"],
            "final_train_cv_gap_pp": final["train_cv_gap_pp"],
            "cv_improvement_60_to_100_pp": change_pp,
        },
    }
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f_learning_curve")
    archive = OUTPUT_PATH.parent / "runs" / run_id / OUTPUT_PATH.name
    archive.parent.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    archive.write_text(payload, encoding="utf-8")
    OUTPUT_PATH.write_text(payload, encoding="utf-8")
    print(f"Laporan: {OUTPUT_PATH}")
    print(f"Arsip run: {archive.parent}")
    return results


if __name__ == "__main__":
    main()
