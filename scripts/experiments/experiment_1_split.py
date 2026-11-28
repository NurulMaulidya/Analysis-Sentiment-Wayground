from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.review_split import cv_review_folds
from scripts.experiments.common import (
    CV_FOLDS, RANDOM_STATE, OUTPUT_DIR, load_development_cohort, print_header,
    resolve_project_path, save_json,
)
from scripts.experiments.experiment_7_regularization import build_pipeline as build_wrapped_pipeline
from shared.final_config import BEST_CONFIG_PATH, verify_best_config_agrees

SPLIT_RATIOS = (0.70, 0.80, 0.90)
OUTPUT_FILE = OUTPUT_DIR / "experiment_1_split_results.json"


# ---------------------------------------------------------------------
# Artifact loading
# ---------------------------------------------------------------------

def load_json(path: Path, name: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"{name} tidak ditemukan:\n{path}\n\n"
            "Experiment 1 membutuhkan artifact konfigurasi sebelumnya. "
            "Gunakan --previous-config <path-json>."
        )

    with path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"{name} harus berupa object JSON: {path}")

    return data


def normalize_ngram(value: Any) -> tuple[int, int]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])

    raise ValueError(f"ngram_range tidak valid: {value!r}")


def collect_candidates(data: dict, keys: tuple[str, ...]) -> list[dict]:
    candidates: list[dict] = []

    for key in keys:
        value = data.get(key)

        if isinstance(value, dict):
            candidates.append(value)

            for nested_key in (
                "configuration",
                "tfidf",
                "svm",
                "best_tfidf",
                "best_svm",
                "locked_tfidf",
                "locked_svm",
            ):
                nested = value.get(nested_key)

                if isinstance(nested, dict):
                    candidates.append(nested)

    return candidates


def extract_tfidf(config: dict) -> dict:
    required = {
        "max_features",
        "ngram_range",
        "sublinear_tf",
        "min_df",
        "max_df",
    }

    candidates = collect_candidates(
        config,
        (
            "tfidf",
            "locked_tfidf",
            "best_tfidf",
            "best_configuration",
            "configuration",
            "best",
        ),
    )

    # Also support a configuration object with nested "model".
    model = config.get("model")
    if isinstance(model, dict):
        candidates.extend(
            collect_candidates(
                model,
                ("tfidf", "configuration", "best"),
            )
        )

    for candidate in candidates:
        if required.issubset(candidate):
            return {
                "max_features": int(candidate["max_features"]),
                "ngram_range": normalize_ngram(candidate["ngram_range"]),
                "sublinear_tf": bool(candidate["sublinear_tf"]),
                "min_df": candidate["min_df"],
                "max_df": candidate["max_df"],
            }

    raise ValueError(
        "Parameter TF-IDF tidak ditemukan di artifact sebelumnya.\n"
        "Required: max_features, ngram_range, sublinear_tf, min_df, max_df."
    )


def extract_svm(config: dict) -> dict:
    candidates = collect_candidates(
        config,
        (
            "svm",
            "locked_svm",
            "best_svm",
            "best_configuration",
            "configuration",
            "best",
        ),
    )

    model = config.get("model")
    if isinstance(model, dict):
        candidates.extend(
            collect_candidates(
                model,
                ("svm", "configuration", "best"),
            )
        )

    for candidate in candidates:
        if "kernel" in candidate and "C" in candidate:
            return {
                "kernel": str(candidate["kernel"]).lower(),
                "C": float(candidate["C"]),
                "gamma": candidate.get("gamma", "scale"),
                "class_weight": candidate.get("class_weight", None),
            }

    raise ValueError(
        "Parameter SVM tidak ditemukan di artifact sebelumnya.\n"
        "Required: kernel dan C."
    )


def validate_previous_config(tfidf: dict, svm: dict) -> None:
    if tfidf["max_features"] <= 0:
        raise ValueError("TF-IDF max_features harus > 0.")

    if tfidf["min_df"] <= 0:
        raise ValueError("TF-IDF min_df harus > 0.")

    if svm["kernel"] not in {"linear", "rbf", "poly", "sigmoid"}:
        raise ValueError(f"Kernel SVM tidak valid: {svm['kernel']}")

    if svm["C"] <= 0:
        raise ValueError(f"SVM C harus > 0: {svm['C']}")

    if svm.get("class_weight") not in (None, "balanced"):
        raise ValueError(
            f"class_weight SVM tidak didukung: {svm.get('class_weight')}"
        )


# ---------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------

def build_pipeline(tfidf_cfg: dict, svm_cfg: dict) -> Pipeline:
    vectorizer = TfidfVectorizer(
        max_features=tfidf_cfg["max_features"],
        ngram_range=tfidf_cfg["ngram_range"],
        sublinear_tf=tfidf_cfg["sublinear_tf"],
        min_df=tfidf_cfg["min_df"],
        max_df=tfidf_cfg["max_df"],
    )

    classifier = SVC(
        kernel=svm_cfg["kernel"],
        C=svm_cfg["C"],
        gamma=svm_cfg.get("gamma", "scale"),
        class_weight=svm_cfg.get("class_weight"),
        random_state=RANDOM_STATE,
    )

    return Pipeline(
        [
            ("tfidf", vectorizer),
            ("svm", classifier),
        ]
    )


# ---------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------

def run_split_experiment(development, text_column, label_column, pipeline, identity, configuration):
    """Bandingkan jumlah data training dengan fold validasi yang sama."""
    X, y = development[text_column], development[label_column]
    folds = cv_review_folds(development, y, n_splits=CV_FOLDS, seed=RANDOM_STATE)
    results = []
    for ratio in SPLIT_RATIOS:
        candidate_folds = []
        for fold_number, (train, validation) in enumerate(folds, start=1):
            selected, _ = train_test_split(
                train, train_size=ratio, random_state=RANDOM_STATE + fold_number,
                stratify=y.iloc[train],
            )
            candidate_folds.append((selected, validation))
        scores = cross_val_score(pipeline, X, y, cv=candidate_folds, scoring="f1_macro", n_jobs=1, error_score="raise")
        row = {
            "train_ratio": ratio,
            "test_ratio": round(1 - ratio, 2),
            "training_pool_rows_per_fold": [len(train) for train, _ in folds],
            "train_samples_per_fold": [len(train) for train, _ in candidate_folds],
            "same_validation_fold_rows": [len(validation) for _, validation in candidate_folds],
            "cv_f1_macro_mean": float(scores.mean()),
            "cv_f1_macro_std": float(scores.std()),
            "cv_scores": scores.tolist(),
            "test_set_used": False,
        }
        results.append(row)
        print(f"[RASIO {ratio:.0%}] Fit per fold {row['train_samples_per_fold']} | Macro F1 CV={scores.mean():.4f}")
    ranked = sorted(results, key=lambda row: (-row["cv_f1_macro_mean"], row["cv_f1_macro_std"], row["train_ratio"]))
    for rank, row in enumerate(ranked, start=1):
        row.update(rank=rank, selected=rank == 1)
    selected = ranked[0]
    return {
        "experiment": "experiment_1_split_ratio_sensitivity",
        "version": "stage5_development_shared_validation_folds",
        "input_identity": identity,
        "dataset": {
            "total_samples": identity["dataset_rows"],
            "development_rows": len(development),
            "reserved_holdout_rows": identity["holdout_rows"],
            "text_column": text_column,
            "label_column": label_column,
        },
        "configuration": configuration,
        "methodology": {
            "ratio_scope": "fraction_of_each_development_cv_training_fold",
            "same_validation_folds": True,
            "holdout_used_for_selection": False,
            "development_holdout_ratio": "Stage 5",
            "selection_method": "highest_cv_macro_f1_then_lower_std",
            "cv_folds": CV_FOLDS,
        },
        "test_set_used_for_selection": False,
        "results": results,
        "selected_result": selected,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Eksperimen sensitivitas rasio train di dalam development Stage 5.")
    parser.add_argument("--data", type=Path, help="CSV canonical. Default memakai dataset aktif.")
    parser.add_argument("--split-dir", type=Path, help="Folder dengan split yang sudah ditetapkan untuk dataset alternatif.")
    parser.add_argument("--previous-config", type=Path, help="Konfigurasi pembanding JSON. Default memakai best_config.json.")
    args = parser.parse_args()
    try:
        source = resolve_project_path(args.previous_config) if args.previous_config else BEST_CONFIG_PATH
        config = load_json(source, "Konfigurasi pembanding")
        if source.resolve() == BEST_CONFIG_PATH.resolve():
            verify_best_config_agrees(path=source)
        tfidf, svm = extract_tfidf(config), extract_svm(config)
        validate_previous_config(tfidf, svm)
        settings = config.get("model", config)
        strategy = settings.get("multiclass", {}).get("strategy")
        imbalance = settings.get("imbalance", {}).get("method", "none")
        if svm["class_weight"] == "balanced" and imbalance == "none":
            imbalance = "class_weight_balanced"
        if strategy in {"ovo", "ovr"}:
            pipeline = build_wrapped_pipeline(tfidf, svm, imbalance, strategy, svm["C"])
        elif strategy is None and imbalance in {"none", "class_weight_balanced"}:
            if imbalance == "class_weight_balanced":
                svm["class_weight"] = "balanced"
            pipeline = build_pipeline(tfidf, svm)
        else:
            raise ValueError(f"Strategi multiclass atau penyeimbangan kelas tidak didukung: {strategy!r}, {imbalance!r}.")

        dataset, dev_ids, identity, source_dataset = load_development_cohort(args.data, args.split_dir)
        development = dataset.iloc[dev_ids]
        print_header("EXPERIMENT 1: SPLIT RATIO SENSITIVITY")
        print(f"[DATA] Development={len(development):,} | holdout disisihkan={identity['holdout_rows']:,}")
        print(f"[BASELINE] {source}")
        result = run_split_experiment(
            development, "processed_text", "sentiment_label_final", pipeline, identity,
            {"config_source": str(source), "dataset_source": str(source_dataset), "tfidf": tfidf, "svm": svm,
             "multiclass": strategy or "native_svc_ovo", "imbalance": imbalance},
        )
        save_json(result, OUTPUT_FILE)
        selected = result["selected_result"]
        print(f"[BEST] Rasio train internal {selected['train_ratio']:.0%} | Macro F1 CV={selected['cv_f1_macro_mean']:.4f}")
        print(f"[OUTPUT] {OUTPUT_FILE}")
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"[FAIL] Eksperimen 1: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
