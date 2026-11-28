"""Present the candidates and decisions recorded for the active model."""

import json
from pathlib import Path

from scripts.experiments.common import load_locked_experiment
from shared.final_config import FINAL_EVALUATION_PATH
from shared.labels import CANONICAL_CLASSES, normalize_label

EARLY_REPORTS = {1: "experiment_1_split_results.json", 2: "experiment_2_threshold.json"}
PARAMETERS = {
    1: ("train_ratio",),
    2: ("threshold",),
    3: ("max_features", "ngram_range", "sublinear_tf", "min_df", "max_df"),
    4: ("kernel", "C", "gamma"),
    5: ("method",),
    6: ("strategy",),
    7: ("C",),
}
MODEL_SECTIONS = {3: "tfidf", 4: "svm", 5: "imbalance", 6: "multiclass"}
CV_KEYS = {
    1: ("cv_f1_macro_mean", "cv_f1_macro_std", "cv_scores"),
    3: ("cv_f1_mean", "cv_f1_std", "cv_f1_scores"),
    4: ("cv_f1_mean", "cv_f1_std", "cv_f1_scores"),
    5: ("cv_macro_f1_mean", "cv_macro_f1_std", "fold_scores"),
    7: ("cv_f1_mean", "cv_f1_std", "cv_f1_scores"),
}


def development_report(number, identity):
    path = FINAL_EVALUATION_PATH.parent / EARLY_REPORTS[number]
    result = json.loads(path.read_text(encoding="utf-8-sig"))
    if result["input_identity"] != identity:
        raise ValueError(f"Eksperimen {number} memakai dataset atau split yang berbeda dari model aktif.")
    return path, result


def class_metrics(report):
    return {label: metrics for name, metrics in report.items()
            if (label := normalize_label(name)) in CANONICAL_CLASSES}


def candidate_metrics(number, row):
    detail = {}
    if number == 2:
        expert = row["expert_validation"]
        detail["per_class"] = class_metrics(expert["per_class"])
        detail["matrix"] = expert["confusion_matrix"]
        return {
            "f1": expert["f1_macro"], "accuracy": expert["accuracy"], "precision": expert["precision_macro"],
            "recall": expert["recall_macro"], "neutral": detail["per_class"]["netral"]["f1-score"],
        }, detail
    if number == 6:
        detail = {"folds": row["fold_results"], "per_class": class_metrics(row["oof_classification_report"]),
                  "matrix": row["oof_confusion_matrix"], "matrix_labels": CANONICAL_CLASSES}
        return {
            "f1": row["mean_f1_macro"], "std": row["std_f1_macro"], "accuracy": row["mean_accuracy"],
            "precision": row["mean_precision_macro"], "recall": row["mean_recall_macro"],
            "weighted": row["mean_f1_weighted"], "neutral": detail["per_class"]["netral"]["f1-score"],
        }, detail
    mean, std, scores = CV_KEYS[number]
    metrics = {"f1": row[mean], "std": row[std]}
    detail["folds"] = [{"fold": i, "f1_macro": score} for i, score in enumerate(row[scores], start=1)]
    if number == 1:
        for fold, train, validation in zip(detail["folds"], row["train_samples_per_fold"], row["same_validation_fold_rows"]):
            fold.update(train=train, validation=validation)
    if number == 3:
        metrics["vocabulary"] = row["actual_vocabulary_size"]
    if number in (3, 4, 5):
        metrics["seconds"] = row["runtime_seconds"]
    if number == 7:
        metrics.update(train=row["train_f1"], gap=row["train_cv_gap"], neutral=row["cv_f1_netral_mean"],
                       gap_pass=row["gap_pass"])
    return metrics, detail


def experiment_rows(number, path, report, active):
    ranked = report["strategies"] if number == 6 else report["results"]
    if number in (1, 3, 4):
        ranked = sorted(ranked, key=lambda row: row["rank"])
    if number == 5:
        ranks = {entry["method"]: entry["rank"] for entry in report["ranking"]}
        ranked = sorted(ranked, key=lambda row: ranks[row["method"]])
    if number == 6:
        ranked = sorted(ranked, key=lambda row: (-row["mean_f1_macro"], row["std_f1_macro"]))
    winner_key = {1: "selected_result", 2: "selected_result", 6: "locked_multiclass"}.get(number, "best")
    keys = PARAMETERS[number]
    selected_parameters = {key: report[winner_key][key] for key in keys}
    candidates = []
    for index, row in enumerate(ranked, start=1):
        params = {key: row[key] for key in keys}
        metrics, detail = candidate_metrics(number, row)
        if number == 2:
            detail["matrix_labels"] = [normalize_label(label) for label in report["configuration"]["sentiment_classes"]]
        candidates.append({
            "id": index, "parameters": params, "metrics": metrics, "detail": detail,
            "selected": params == selected_parameters,
            "active": active is not None and all(active[key] == value for key, value in params.items()),
            "rank": index if number in (1, 3, 4, 5, 6) else None,
        })
    winner = next(candidate for candidate in candidates if candidate["selected"])
    experiment = {"number": number, "artifact": path.name, "candidates": candidates, "winner_id": winner["id"]}
    if number == 2:
        experiment["expert_rows"] = report["expert_validation"]["n"]
        experiment["expert_holdout_rows"] = report["dataset"]["expert_holdout_rows_excluded"]
        experiment["comparison_threshold"] = report["configuration"]["configured_threshold"]
    if number == 3:
        experiment["baseline_svm"] = report["fixed_svm_baseline"]
        experiment["tied_configs"] = report["tie_analysis"]["number_of_exact_best_configs"]
    if number == 7:
        experiment.update(reference_C=report["reference_C_from_experiment_4"],
                          gap_threshold=report["gap_threshold"], selection_status=report["selection_status"])
    return experiment


def overview(lock, evaluation):
    identity = lock["input_identity"]
    model = evaluation["configuration"]
    threshold = lock["labeling"]["neutral_threshold"]
    active = {2: {"threshold": threshold}, **{number: model[section] for number, section in MODEL_SECTIONS.items()}}
    results = []
    for number in range(1, 8):
        try:
            path, report = (development_report(number, identity) if number in EARLY_REPORTS
                            else load_locked_experiment(lock, number, identity))
        except (FileNotFoundError, ValueError) as exc:
            results.append({"number": number, "error": str(exc) if isinstance(exc, ValueError)
                            else f"Artefak Eksperimen {number} belum tersedia."})
        else:
            results.append(experiment_rows(number, path, report, active.get(number)))
    manifest = (lock.get("experiment_verification") or {}).get("run_manifest")
    return {
        "experiments": results, "model": model, "threshold": threshold,
        "model_version": evaluation["model_version"], "run": Path(manifest).parent.name if manifest else None,
        "cv_folds": identity["cv_folds"], "random_state": identity["random_state"],
        "development_rows": identity["development_rows"], "holdout_rows": identity["holdout_rows"],
        "holdout_used_for_selection": lock["evaluation"]["holdout_test_used_for_selection"],
        "cv": lock["evaluation"]["cv"], "cv_std": lock["evaluation"]["cv_std"],
        "holdout": evaluation["holdout_metrics"],
    }
