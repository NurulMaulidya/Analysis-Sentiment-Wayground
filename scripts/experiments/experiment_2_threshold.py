"""Evaluasi kandidat ambang sentimen terhadap label pakar pada development."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from sklearn.metrics import classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.integrate_expert_labels import DEFAULT_EXPERT, match_expert_labels, read_table
from pipeline.run_pipeline import sha256
from scripts.experiments.common import OUTPUT_DIR, load_development_cohort, print_header, resolve_project_path, save_json
from shared.final_config import NEUTRAL_THRESHOLD, SENTIMENT_CLASSES
from shared.lexicon import classify_sentiment

CANDIDATE_THRESHOLDS = (0.0, 0.1, 0.2, 0.3, 0.5, 1.0, 1.5, 2.0)
OUTPUT_FILE = OUTPUT_DIR / "experiment_2_threshold.json"


def run_threshold_experiment(dataset, development_ids, expert_df, identity, baseline=None):
    active = NEUTRAL_THRESHOLD
    baseline = active if baseline is None else baseline
    if not math.isfinite(baseline) or baseline < 0:
        raise ValueError("Threshold pembanding harus berupa angka finite dan tidak negatif.")

    matched, audit, summary = match_expert_labels(dataset, expert_df)
    labels = matched["sentiment_label_expert"]
    if int(labels.isin(SENTIMENT_CLASSES).sum()) != int(audit["match_status"].eq("Matched").sum()):
        raise ValueError("Lebih dari satu anotasi pakar cocok dengan baris dataset yang sama.")
    development = dataset.iloc[development_ids]
    expert_development = labels.loc[development.index]
    expert_development = expert_development.loc[expert_development.isin(SENTIMENT_CLASSES)]
    if set(expert_development) != set(SENTIMENT_CLASSES):
        raise ValueError("Pakar di development harus mencakup Positif, Netral, dan Negatif.")

    texts = development["processed_text"]
    clauses = development["processed_clauses"].map(json.loads)
    if any(text.split() != " ".join(token for group in groups for token in group).split()
           for text, groups in zip(texts, clauses)):
        raise ValueError("Klausa hasil preprocessing tidak sesuai dengan processed_text.")

    thresholds = sorted(set(CANDIDATE_THRESHOLDS) | {active, baseline})
    holdout_excluded = int(labels.isin(SENTIMENT_CLASSES).sum()) - len(expert_development)
    results = []
    print(f"[PAKAR] Development={len(expert_development):,} | anotasi holdout disisihkan={holdout_excluded:,}")
    print(f"[CONFIG] Stage 3={active:g} | pembanding={baseline:g} | kandidat={thresholds}")
    for threshold in thresholds:
        prediction = development["processed_text"].copy()
        prediction[:] = [
            classify_sentiment(text, threshold=threshold, clauses=groups)["label"]
            for text, groups in zip(texts, clauses)
        ]
        if threshold == active and not prediction.eq(development["sentiment_label"]).all():
            raise ValueError("Skor kandidat pada threshold aktif berbeda dari label otomatis Stage 3.")
        observed = prediction.loc[expert_development.index]
        metrics = classification_report(expert_development, observed, labels=SENTIMENT_CLASSES,
                                        output_dict=True, zero_division=0)
        counts = prediction.value_counts()
        rows = {
            "threshold": threshold,
            "expert_validation": {
                "n": len(expert_development),
                "accuracy": metrics["accuracy"],
                "precision_macro": metrics["macro avg"]["precision"],
                "recall_macro": metrics["macro avg"]["recall"],
                "f1_macro": metrics["macro avg"]["f1-score"],
                "per_class": {label: metrics[label] for label in SENTIMENT_CLASSES},
                "confusion_matrix": confusion_matrix(expert_development, observed, labels=SENTIMENT_CLASSES).tolist(),
            },
            "development_distribution": {
                label: {"count": int(counts.get(label, 0)), "percentage": 100 * int(counts.get(label, 0)) / len(development)}
                for label in SENTIMENT_CLASSES
            },
        }
        results.append(rows)
        print(f"T={threshold:g} | Macro F1={metrics['macro avg']['f1-score']:.4f} | F1 Netral={metrics['Netral']['f1-score']:.4f}")
    selected = max(results, key=lambda row: (row["expert_validation"]["f1_macro"],
                                               row["expert_validation"]["accuracy"], -row["threshold"]))
    for result in results:
        result["selected"] = result is selected
    return {
        "experiment": "experiment_2_threshold",
        "version": "development_experts_with_canonical_clauses",
        "input_identity": identity,
        "methodology": {
            "selection_scope": "expert_annotations_from_stage5_development",
            "holdout_used_for_selection": False,
            "uses_processed_clauses": True,
            "primary_metric": "f1_macro",
            "tie_breaker": ["accuracy", "lower_threshold"],
        },
        "dataset": {
            "canonical_rows": len(dataset),
            "development_rows": len(development),
            "expert_rows_after_label_validation": summary["expert_meta"]["expert_rows_valid"],
            "expert_matched_unique_rows": len(expert_development) + holdout_excluded,
            "expert_holdout_rows_excluded": holdout_excluded,
            "text_column": "processed_text",
        },
        "expert_validation": {
            "n": len(expert_development),
            "class_distribution": expert_development.value_counts().to_dict(),
            "matching": {key: count for key, count in summary["matching"].items() if key not in {"label_same", "label_changed"}},
        },
        "configuration": {
            "active_stage3_threshold": active,
            "configured_threshold": baseline,
            "candidate_thresholds": thresholds,
            "selected_threshold": selected["threshold"],
            "sentiment_classes": SENTIMENT_CLASSES,
        },
        "results": results,
        "selected_result": selected,
        "configured_result": next(result for result in results if result["threshold"] == baseline),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="CSV canonical. Default memakai dataset aktif.")
    parser.add_argument("--split-dir", type=Path, help="Folder dengan split yang sudah ditetapkan untuk dataset alternatif.")
    parser.add_argument("--expert", type=Path, default=DEFAULT_EXPERT, help="Form label pakar.")
    parser.add_argument("--text-column", default="processed_text", help="Kolom teks yang sesuai dengan processed_clauses.")
    parser.add_argument("--configured-threshold", type=float, help="Pembanding eksplisit. Default mengikuti threshold aktif Stage 3.")
    args = parser.parse_args()
    try:
        dataset, development_ids, identity, dataset_path = load_development_cohort(args.data, args.split_dir)
        if args.text_column != "processed_text" and not dataset[args.text_column].equals(dataset["processed_text"]):
            raise ValueError("--text-column harus sesuai dengan processed_text yang membentuk processed_clauses.")
        expert_path = resolve_project_path(args.expert)
        expert, _ = read_table(expert_path)
        print_header("EXPERIMENT 2: THRESHOLD NETRAL PADA DEVELOPMENT")
        report = run_threshold_experiment(dataset, development_ids, expert, identity, args.configured_threshold)
        report["dataset"].update(path=str(dataset_path), expert_file=str(expert_path), expert_sha256=sha256(expert_path))
        save_json(report, OUTPUT_FILE)
        best = report["selected_result"]
        delta = best["expert_validation"]["f1_macro"] - report["configured_result"]["expert_validation"]["f1_macro"]
        print(f"[BEST] Threshold kandidat={best['threshold']:g} | Macro F1={best['expert_validation']['f1_macro']:.4f} | Delta={delta:+.4f}")
        print(f"[OUTPUT] {OUTPUT_FILE}")
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"[FAIL] Eksperimen 2: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
