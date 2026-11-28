"""Verify repeatability on the locked model configuration and official Stage 5 split."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.run_pipeline import STAGE5_DEV, STAGE5_DIR, STAGE5_HOLDOUT, read_auto, sha256
from scripts.experiments.common import load_development_cohort, load_locked_experiment
from scripts.train_final_model import build_final_pipeline, saved_final_evaluation
from shared.final_config import (
    BEST_CONFIG_PATH,
    FINAL_EVALUATION_PATH,
    FINAL_MODEL_CONFIG,
    FINAL_PIPELINE_PATH,
    FINAL_PREDICTIONS_PATH,
    LABEL_COLUMN,
    TEXT_COLUMN,
    model_configuration_sha256,
    verify_best_config_agrees,
)
from shared.labels import CANONICAL_CLASSES

OUTPUT_PATH = FINAL_EVALUATION_PATH.with_name("reproducibility_test_final.json")
NUMBER_OF_RUNS = 3


def prediction_hash(labels) -> str:
    return hashlib.sha256("\n".join(labels).encode("utf-8")).hexdigest()


def read_reference_predictions(holdout):
    predictions = read_auto(FINAL_PREDICTIONS_PATH, keep_default_na=False)
    expected = holdout.rename(columns={LABEL_COLUMN: "actual_sentiment"})
    fields = ["dataset_index", "reviewId", TEXT_COLUMN, "actual_sentiment"]
    if any(predictions[key].tolist() != expected[key].tolist() for key in fields):
        raise ValueError("Urutan, teks, atau label prediksi tersimpan berbeda dari holdout Stage 5.")
    reference = predictions["predicted_sentiment"]
    if not reference.isin(CANONICAL_CLASSES).all():
        raise ValueError("Prediksi tersimpan memiliki label yang tidak dikenal.")
    return reference.to_numpy()


def save_report(report: dict) -> None:
    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=OUTPUT_PATH.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(OUTPUT_PATH)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> bool:
    lock = verify_best_config_agrees()
    dataset, development_ids, identity, dataset_path = load_development_cohort(split_dir=STAGE5_DIR)
    if identity != lock["input_identity"]:
        raise ValueError("Dataset dan split Stage 5 berbeda dari konfigurasi terkunci.")
    evidence = {f"exp{number}": str(load_locked_experiment(lock, number, identity)[0])
                for number in range(3, 8)}
    training_identity = {key: identity[key] for key in ("dataset_sha256", "development_sha256", "holdout_sha256")}
    training_identity["config_sha256"] = model_configuration_sha256()
    evaluation = saved_final_evaluation(training_identity)
    if evaluation is None:
        raise ValueError("Artefak evaluasi final berbeda dari dataset, split, atau konfigurasi aktif.")
    active_model = joblib.load(FINAL_PIPELINE_PATH)
    if getattr(active_model, "wayground_training_identity_", None) != evaluation["identity"]:
        raise ValueError("Identitas model aktif berbeda dari evaluasi final.")

    _, holdout_ids = dataset.attrs["experiment_split"]
    development = dataset.iloc[development_ids]
    holdout = dataset.iloc[holdout_ids].assign(dataset_index=holdout_ids)
    X_dev, y_dev = development[TEXT_COLUMN].to_numpy(), development[LABEL_COLUMN].to_numpy()
    X_holdout, y_holdout = holdout[TEXT_COLUMN].to_numpy(), holdout[LABEL_COLUMN].to_numpy()
    saved_predictions = read_reference_predictions(holdout)
    stored_matrix = confusion_matrix(y_holdout, saved_predictions, labels=evaluation["confusion_matrix_labels"])
    if stored_matrix.tolist() != evaluation["confusion_matrix"]:
        raise ValueError("Prediksi tersimpan berbeda dari confusion matrix evaluasi final.")

    print("UJI REPRODUKSIBILITAS MODEL FINAL")
    print(f"Model {evaluation['model_version']} | development {len(development):,} | holdout Stage 5 {len(holdout):,}")
    print(f"Konfigurasi: {BEST_CONFIG_PATH}")
    runs, predictions = [], []
    for number in range(1, NUMBER_OF_RUNS + 1):
        fitted = build_final_pipeline().fit(X_dev, y_dev)
        predicted = fitted.predict(X_holdout)
        predictions.append(predicted)
        record = {
            "run": number, "prediction_count": len(predicted), "prediction_hash": prediction_hash(predicted),
            "accuracy": float(accuracy_score(y_holdout, predicted)),
            "f1_macro": float(f1_score(y_holdout, predicted, labels=CANONICAL_CLASSES,
                                      average="macro", zero_division=0)),
            "match_with_saved_predictions": bool(np.array_equal(saved_predictions, predicted)),
        }
        runs.append(record)
        print(f"Run {number} | akurasi {record['accuracy']:.4%} | Macro F1 {record['f1_macro']:.4%} "
              f"| cocok dengan prediksi tersimpan: {record['match_with_saved_predictions']}")

    comparisons = [
        {"run_a": 1, "run_b": number, "identical": bool(np.array_equal(predictions[0], values)),
         "different_predictions": int(np.count_nonzero(predictions[0] != values))}
        for number, values in enumerate(predictions[1:], start=2)
    ]
    identical = all(row["identical"] for row in comparisons)
    saved_match = all(run["match_with_saved_predictions"] for run in runs)
    model_match = bool(np.array_equal(active_model.predict(X_holdout), saved_predictions))
    metrics_match = all(
        np.isclose(run[key], evaluation["holdout_metrics"][key], rtol=0, atol=1e-12)
        for run in runs for key in ("accuracy", "f1_macro")
    )
    success = identical and saved_match and model_match and metrics_match
    report = {
        "experiment": "reproducibility_test_final",
        "checked_at": datetime.now().astimezone().isoformat(),
        "verdict": "PASS" if success else "FAIL",
        "model_version": evaluation["model_version"],
        "input_identity": identity,
        "configuration_source": {"lock": str(BEST_CONFIG_PATH), "locked_evidence": evidence,
                                 "model_configuration_sha256": training_identity["config_sha256"]},
        "final_configuration": FINAL_MODEL_CONFIG,
        "random_state": identity["random_state"],
        "number_of_runs": NUMBER_OF_RUNS,
        "methodology": {"fit_scope": "stage5_development", "prediction_scope": "stage5_holdout",
                        "holdout_used_for_selection": False},
        "dataset": {"path": str(dataset_path), "total_rows": len(dataset), "development": str(STAGE5_DEV),
                    "development_rows": len(development), "holdout": str(STAGE5_HOLDOUT),
                    "holdout_rows": len(holdout)},
        "runs": runs,
        "run_consistency": {"all_runs_identical": identical, "pairwise_comparison": comparisons},
        "existing_artifact": {"predictions": str(FINAL_PREDICTIONS_PATH), "sha256": sha256(FINAL_PREDICTIONS_PATH),
                              "prediction_hash": prediction_hash(saved_predictions),
                              "match_with_run_1": runs[0]["match_with_saved_predictions"],
                              "all_runs_match": saved_match, "active_pipeline_matches": model_match,
                              "saved_metrics_match": bool(metrics_match)},
    }
    save_report(report)
    print(f"[{report['verdict']}] Laporan: {OUTPUT_PATH}")
    return success


if __name__ == "__main__":
    try:
        raise SystemExit(0 if main() else 1)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"[FAIL] Uji reproduksibilitas: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
