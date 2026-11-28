"""Diagnostik OOF untuk konfigurasi final pada development Stage 5."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import classification_report

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.experiments.common import load_development_cohort
from scripts.train_final_model import EXPECTED_CLASSES, build_final_pipeline
from shared.final_config import (
    BEST_CONFIG_PATH, CV_FOLDS, FINAL_EVALUATION_PATH, FINAL_MODEL_CONFIG, LABEL_COLUMN, RANDOM_STATE,
    TEXT_COLUMN, matches_training_identity, model_configuration_sha256, verify_best_config_agrees,
)
from shared.model_input import has_model_features
from shared.review_split import cv_review_folds

OUTPUT_PATH = PROJECT_ROOT / "output" / "experiments" / "oof_generalization_final.json"
OUTPUT_CSV_PATH = OUTPUT_PATH.with_name("oof_generalization_final_summary.csv")


def macro_metrics(y_true, y_pred):
    report = classification_report(y_true, y_pred, labels=EXPECTED_CLASSES, output_dict=True, zero_division=0)
    macro = report["macro avg"]
    return {
        "accuracy": float(np.mean(np.asarray(y_true) == y_pred)),
        "f1_macro": macro["f1-score"],
        "precision_macro": macro["precision"],
        "recall_macro": macro["recall"],
        "per_class": {label: report[label] for label in EXPECTED_CLASSES},
    }


def development_folds(labels, reviews=None):
    frame = pd.DataFrame(index=labels.index) if reviews is None else reviews
    return cv_review_folds(frame, labels, n_splits=CV_FOLDS, seed=RANDOM_STATE)


def evaluate_fold(estimator, X, y, train, validation):
    fitted = clone(estimator).fit(X.iloc[train], y.iloc[train])
    predictions = fitted.predict(X.iloc[validation])
    represented = has_model_features(fitted.named_steps["tfidf"].transform(X.iloc[validation]))
    metrics = macro_metrics(y.iloc[validation], predictions)
    train_f1 = macro_metrics(y.iloc[train], fitted.predict(X.iloc[train]))["f1_macro"]
    return predictions, represented, {
        "train_size": len(train), "validation_size": len(validation),
        "train_f1_macro": train_f1, "train_validation_gap": train_f1 - metrics["f1_macro"], **metrics,
    }


def operational_metrics(development, predictions, represented):
    labels = development[LABEL_COLUMN]
    expert = development["label_source"].eq("Expert").to_numpy()
    deployment = np.where(represented, predictions, "__tanpa_fitur__")
    return {
        "coverage": float(represented.mean()),
        "oov_rows": int((~represented).sum()),
        "operational_oof": macro_metrics(labels, deployment),
        "operational_expert_oof": macro_metrics(labels.iloc[expert], deployment[expert]) if expert.any() else None,
    }


def summarize_folds(development, predictions, folds):
    gold = development[LABEL_COLUMN]
    expert = development["label_source"].eq("Expert").to_numpy()
    scores = [fold["f1_macro"] for fold in folds]
    return {
        "oof": {**macro_metrics(gold, predictions), "folds": folds},
        "cv": {
            "macro_f1_mean": float(np.mean(scores)), "macro_f1_std": float(np.std(scores)),
            "paired_train_validation_gap_mean": float(np.mean([fold["train_validation_gap"] for fold in folds])),
        },
        "expert_oof": ({"rows": int(expert.sum()), **macro_metrics(gold.iloc[expert], predictions[expert])}
                       if expert.any() else None),
    }


def read_saved_holdout(identity: dict):
    if not FINAL_EVALUATION_PATH.is_file():
        return None
    report = json.loads(FINAL_EVALUATION_PATH.read_text(encoding="utf-8-sig"))
    expected = {key: identity[key] for key in ("dataset_sha256", "development_sha256", "holdout_sha256")}
    expected["config_sha256"] = model_configuration_sha256()
    if not matches_training_identity(report, expected, "configuration"):
        return None
    return {"source": str(FINAL_EVALUATION_PATH), **report["holdout_metrics"]}


def main() -> int:
    lock = verify_best_config_agrees()
    dataset, dev_ids, identity, _ = load_development_cohort()
    development = dataset.iloc[dev_ids]
    X, y = development[TEXT_COLUMN], development[LABEL_COLUMN]
    estimator = build_final_pipeline()

    print("OUT-OF-FOLD GENERALIZATION ANALYSIS - LOCKED MODEL")
    print(f"Konfigurasi: {BEST_CONFIG_PATH}")
    print(FINAL_MODEL_CONFIG)
    print(f"Development: {len(X):,} | holdout disisihkan: {identity['holdout_rows']:,}")
    train_model = clone(estimator).fit(X, y)
    train_metrics = macro_metrics(y, train_model.predict(X))
    oof = np.full(len(X), None, dtype=object)
    represented = np.zeros(len(X), dtype=bool)
    details = []
    for number, (train, validation) in enumerate(development_folds(y, development), start=1):
        predictions, coverage, fold = evaluate_fold(estimator, X, y, train, validation)
        oof[validation] = predictions
        represented[validation] = coverage
        details.append({"fold": number, **fold})
        print(f"Fold {number}: train={len(train)}, validasi={len(validation)}, Macro F1={fold['f1_macro']:.4f}")
    if pd.isna(oof).any():
        raise RuntimeError("Prediksi OOF tidak lengkap.")

    diagnostics = summarize_folds(development, oof, details)
    operational = operational_metrics(development, oof, represented)
    holdout = read_saved_holdout(identity)
    train_f1 = train_metrics["f1_macro"]
    oof_f1 = diagnostics["oof"]["f1_macro"]
    cv_f1 = diagnostics["cv"]["macro_f1_mean"]
    gaps = {"train_oof": train_f1 - oof_f1}
    if holdout is not None:
        f1 = holdout["f1_macro"]
        gaps.update(train_holdout=train_f1 - f1, cv_holdout=cv_f1 - f1, oof_holdout=oof_f1 - f1)

    results = {
        "experiment": "oof_generalization_final",
        "input_identity": identity,
        "configuration_source": {"type": "locked_model", "path": str(BEST_CONFIG_PATH),
                                 "model_configuration_sha256": model_configuration_sha256()},
        "configuration": lock["model"],
        "methodology": {
            "random_state": RANDOM_STATE, "cv_folds": CV_FOLDS,
            "holdout_used_for_selection": False, "oof_is_true_out_of_fold": True,
            "tfidf_fit_scope": "train_fold_only", "holdout_report_scope": "existing_final_evaluation",
        },
        "dataset": {
            "total_rows": len(dataset), "development_rows": len(X), "holdout_rows": identity["holdout_rows"],
            "class_distribution": dataset[LABEL_COLUMN].value_counts().to_dict(),
        },
        "train": train_metrics, **diagnostics, "deployment": operational,
        "holdout": holdout, "generalization_gaps": gaps,
    }
    rows = [
        ("Train Macro F1", train_f1), ("OOF Macro F1", oof_f1),
        ("CV Macro F1 Mean", cv_f1), ("CV Macro F1 Std", diagnostics["cv"]["macro_f1_std"]),
        ("Train-OOF Gap", gaps["train_oof"]),
        ("Mean Paired Train-Validation Gap", diagnostics["cv"]["paired_train_validation_gap_mean"]),
        ("OOF Coverage", operational["coverage"]), ("OOF Rows Without Features", operational["oov_rows"]),
        ("Operational OOF Macro F1", operational["operational_oof"]["f1_macro"]),
    ]
    if holdout is not None:
        rows.extend([
            ("Holdout Macro F1", holdout["f1_macro"]), ("Train-Holdout Gap", gaps["train_holdout"]),
            ("CV-Holdout Gap", gaps["cv_holdout"]), ("OOF-Holdout Gap", gaps["oof_holdout"]),
        ])
    run_dir = OUTPUT_PATH.parent / "runs" / f"{datetime.now():%Y%m%d_%H%M%S_%f}_oof"
    run_dir.mkdir(parents=True)
    table = pd.DataFrame(rows, columns=["metric", "value"])
    payload = json.dumps(results, indent=2, ensure_ascii=False)
    for directory in (run_dir, OUTPUT_PATH.parent):
        (directory / OUTPUT_PATH.name).write_text(payload, encoding="utf-8")
        table.to_csv(directory / OUTPUT_CSV_PATH.name, index=False, encoding="utf-8-sig")

    print(f"Macro F1: train={train_f1:.4f} | OOF={oof_f1:.4f} | mean CV={cv_f1:.4f}")
    print(f"Gap latih–OOF: {gaps['train_oof'] * 100:.2f} pp | "
          f"Rata-rata gap dalam fold: {diagnostics['cv']['paired_train_validation_gap_mean'] * 100:.2f} pp")
    if holdout is not None:
        print(f"Holdout tersimpan: Macro F1={holdout['f1_macro']:.4f}")
    expert = diagnostics["expert_oof"]
    if expert:
        print(f"OOF pakar ({expert['rows']} ulasan): Macro F1={expert['f1_macro']:.4f} | "
              f"F1 Netral={expert['per_class']['netral']['f1-score']:.4f}")
    print(f"Cakupan OOF: {operational['coverage']:.2%} | ulasan tanpa fitur: {operational['oov_rows']:,} | "
          f"Macro F1 dengan abstensi dihitung sebagai kesalahan: {operational['operational_oof']['f1_macro']:.4f}")
    print(f"Laporan: {OUTPUT_PATH}")
    print(f"Arsip run: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
