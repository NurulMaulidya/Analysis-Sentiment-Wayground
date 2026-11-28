from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import cross_validate
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.review_split import cv_review_folds
from scripts.experiments.common import (
    CV_FOLDS, EXPERIMENT_OUTPUT_DIR, RANDOM_STATE, load_development_cohort, load_experiment_artifact,
)
from shared.final_config import LABEL_COLUMN, TEXT_COLUMN

# Artifact chain: Exp3 -> TF-IDF, Exp4 -> SVM/kernel,
# Exp5 -> imbalance, Exp6 -> multiclass strategy.
EXP3_RESULT_CANDIDATES = (
    EXPERIMENT_OUTPUT_DIR / "experiment_3_tfidf_results.json",
)
EXP4_RESULT_CANDIDATES = (
    EXPERIMENT_OUTPUT_DIR / "experiment_4_svm_results.json",
)
EXP5_RESULT_CANDIDATES = (
    EXPERIMENT_OUTPUT_DIR / "experiment_5_class_imbalance_results.json",
)
EXP6_RESULT_CANDIDATES = (
    EXPERIMENT_OUTPUT_DIR / "experiment_6_ovo_ovr_results.json",
)

OUTPUT_JSON = EXPERIMENT_OUTPUT_DIR / "experiment_7_regularization_gap_constrained.json"
OUTPUT_CSV = EXPERIMENT_OUTPUT_DIR / "experiment_7_regularization_gap_constrained.csv"

GAP_THRESHOLD = 0.03

# C is the ONLY hyperparameter intentionally changed in Experiment 7.
C_VALUES = (0.01, 0.05, 0.06, 0.1, 0.5, 1.0, 1.5, 2.0)


def resolve_artifact(candidates: tuple[Path, ...], name: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    joined = "\n".join(f"  - {p}" for p in candidates)
    raise FileNotFoundError(
        f"{name} tidak ditemukan. Jalankan eksperimen sebelumnya terlebih dahulu.\n"
        f"Dicari pada:\n{joined}"
    )


def load_json(path: Path, name: str) -> dict:
    return load_experiment_artifact(path, name)


def normalize_ngram(value: Any) -> tuple:
    if isinstance(value, (list, tuple)):
        return tuple(value)
    raise ValueError(f"ngram_range tidak valid: {value!r}")


def _candidate_dicts(data: dict, top_keys: tuple[str, ...], nested_keys: tuple[str, ...]):
    candidates = []

    for key in top_keys:
        value = data.get(key)
        if isinstance(value, dict):
            candidates.append(value)
            for nested_key in nested_keys:
                nested = value.get(nested_key)
                if isinstance(nested, dict):
                    candidates.append(nested)

    return candidates


def extract_tfidf(exp3: dict) -> dict:
    required = {"max_features", "ngram_range", "sublinear_tf", "min_df", "max_df"}

    candidates = _candidate_dicts(
        exp3,
        ("locked_tfidf", "best_configuration", "best"),
        ("tfidf", "best_tfidf", "configuration"),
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
        "Parameter TF-IDF dari Experiment 3 tidak ditemukan "
        "di artifact yang tersedia."
    )


def extract_svm(exp4: dict) -> dict:
    candidates = _candidate_dicts(
        exp4,
        ("locked_svm", "best_configuration", "best"),
        ("svm", "best_svm", "configuration"),
    )

    for candidate in candidates:
        if "kernel" in candidate and "C" in candidate:
            return {
                "kernel": str(candidate["kernel"]).lower(),
                "C": float(candidate["C"]),
                "gamma": candidate.get("gamma", "scale"),
            }

    raise ValueError(
        "Parameter SVM dari Experiment 4 tidak ditemukan "
        "di artifact yang tersedia."
    )


def extract_imbalance(exp5: dict) -> dict:
    candidates = []

    locked = exp5.get("locked_imbalance")
    if isinstance(locked, dict):
        candidates.append(locked)

    best = exp5.get("best")
    if isinstance(best, dict):
        candidates.append(best)

    for candidate in candidates:
        if "method" in candidate:
            return {
                "method": str(candidate["method"]).lower(),
                "cv_macro_f1_mean": float(
                    candidate.get("cv_macro_f1_mean", np.nan)
                ),
                "cv_macro_f1_std": float(
                    candidate.get("cv_macro_f1_std", np.nan)
                ),
            }

    raise ValueError(
        "Metode class imbalance dari Experiment 5 tidak ditemukan."
    )


def extract_multiclass(exp6: dict) -> dict:
    locked = exp6.get("locked_multiclass")
    if isinstance(locked, dict) and "strategy" in locked:
        return {
            "strategy": str(locked["strategy"]).lower(),
            "cv_macro_f1_mean": float(
                locked.get("mean_f1_macro", np.nan)
            ),
            "cv_macro_f1_std": float(
                locked.get("std_f1_macro", np.nan)
            ),
        }

    for key in ("winner_by_cv_f1_macro", "winner", "best"):
        value = exp6.get(key)

        if isinstance(value, str):
            return {"strategy": value.lower()}

        if isinstance(value, dict) and "strategy" in value:
            return {
                "strategy": str(value["strategy"]).lower(),
                "cv_macro_f1_mean": float(
                    value.get("mean_f1_macro", value.get("cv_macro_f1_mean", np.nan))
                ),
                "cv_macro_f1_std": float(
                    value.get("std_f1_macro", value.get("cv_macro_f1_std", np.nan))
                ),
            }

    raise ValueError(
        "Strategi multiclass dari Experiment 6 tidak ditemukan."
    )


def validate_chain(tfidf: dict, svm: dict, imbalance: dict, multiclass: dict):
    if tfidf["max_features"] <= 0:
        raise ValueError("TF-IDF max_features harus > 0.")

    if len(tfidf["ngram_range"]) != 2:
        raise ValueError("TF-IDF ngram_range tidak valid.")

    if svm["kernel"] not in {"linear", "rbf", "poly", "sigmoid"}:
        raise ValueError(f"Kernel SVM tidak valid: {svm['kernel']}")

    if imbalance["method"] not in {
        "none",
        "class_weight_balanced",
        "random_over",
        "random_under",
        "smote",
    }:
        raise ValueError(f"Metode imbalance tidak dikenali: {imbalance['method']}")

    if multiclass["strategy"] not in {"ovo", "ovr"}:
        raise ValueError(
            f"Strategi multiclass tidak valid: {multiclass['strategy']}"
        )

    print("[ARTIFACT CHAIN] PASS")
    print(f"  Exp3 TF-IDF     : {tfidf}")
    print(f"  Exp4 SVM kernel : {svm['kernel']}")
    print(f"  Exp4 C referensi : {svm['C']}")
    print(f"  Exp5 imbalance  : {imbalance['method']}")
    print(f"  Exp6 multiclass : {multiclass['strategy']}")


def build_pipeline(tfidf_cfg: dict, svm_cfg: dict, imbalance_method: str,
                    multiclass_strategy: str, C: float):
    vectorizer = TfidfVectorizer(
        max_features=tfidf_cfg["max_features"],
        ngram_range=tfidf_cfg["ngram_range"],
        sublinear_tf=tfidf_cfg["sublinear_tf"],
        min_df=tfidf_cfg["min_df"],
        max_df=tfidf_cfg["max_df"],
    )

    class_weight = (
        "balanced" if imbalance_method == "class_weight_balanced" else None
    )

    base_svm = SVC(
        kernel=svm_cfg["kernel"],
        C=float(C),
        gamma=svm_cfg.get("gamma", "scale"),
        class_weight=class_weight,
        probability=False,
    )

    if multiclass_strategy == "ovo":
        classifier = OneVsOneClassifier(base_svm)
    else:
        classifier = OneVsRestClassifier(base_svm)

    # No resampling method is inserted here unless Experiment 5 selected it.
    # For resampling methods, use an imblearn pipeline so resampling happens
    # inside each CV training fold.
    if imbalance_method == "none" or imbalance_method == "class_weight_balanced":
        return Pipeline([
            ("tfidf", vectorizer),
            ("classifier", classifier),
        ])

    try:
        from imblearn.over_sampling import RandomOverSampler, SMOTE
        from imblearn.under_sampling import RandomUnderSampler
        from imblearn.pipeline import Pipeline as ImbPipeline
    except ImportError as exc:
        raise ImportError(
            "Experiment 5 memilih metode resampling, tetapi imbalanced-learn "
            "belum terpasang. Install dengan: pip install imbalanced-learn"
        ) from exc

    if imbalance_method == "random_over":
        sampler = RandomOverSampler(random_state=RANDOM_STATE)
    elif imbalance_method == "random_under":
        sampler = RandomUnderSampler(random_state=RANDOM_STATE)
    elif imbalance_method == "smote":
        sampler = SMOTE(random_state=RANDOM_STATE)
    else:
        raise ValueError(f"Metode imbalance tidak didukung: {imbalance_method}")

    return ImbPipeline([
        ("tfidf", vectorizer),
        ("sampler", sampler),
        ("classifier", classifier),
    ])


def evaluate(pipe, X, y, cv):
    scoring = {
        "f1_macro": "f1_macro",
        "f1_netral": make_scorer(f1_score, labels=["netral"], average="macro", zero_division=0),
    }
    scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, return_train_score=True, error_score="raise")
    validation = scores["test_f1_macro"]
    return {
        "train_f1": float(scores["train_f1_macro"].mean()),
        "cv_f1_mean": float(validation.mean()),
        "cv_f1_std": float(validation.std()),
        "cv_f1_netral_mean": float(scores["test_f1_netral"].mean()),
        "train_cv_gap": float((scores["train_f1_macro"] - validation).mean()),
        "cv_f1_scores": validation.tolist(),
    }


def select_diagnostic_candidate(results, reference):
    eligible = [
        row for row in results
        if row["cv_f1_mean"] >= reference["cv_f1_mean"]
        and row["cv_f1_netral_mean"] >= reference["cv_f1_netral_mean"]
        and row["train_cv_gap"] < reference["train_cv_gap"]
    ]
    return max(
        eligible,
        key=lambda row: (row["cv_f1_mean"], row["cv_f1_netral_mean"], -row["train_cv_gap"]),
        default=reference,
    )


def main():
    start = time.perf_counter()

    print("=" * 80)
    print("EXPERIMENT 7 - SVM REGULARIZATION / GENERALIZATION GAP")
    print("=" * 80)
    print(
        "Tujuan: mengevaluasi C dengan konfigurasi Exp3-Exp6 tetap terkunci "
        "dan holdout tidak digunakan."
    )
    print(
        "Ambang gap 3 pp dilaporkan sebagai diagnostik. Kandidat dibandingkan dengan C dari Experiment 4."
    )

    exp3_path = resolve_artifact(EXP3_RESULT_CANDIDATES, "Experiment 3")
    exp4_path = resolve_artifact(EXP4_RESULT_CANDIDATES, "Experiment 4")
    exp5_path = resolve_artifact(EXP5_RESULT_CANDIDATES, "Experiment 5")
    exp6_path = resolve_artifact(EXP6_RESULT_CANDIDATES, "Experiment 6")

    exp3 = load_json(exp3_path, "Experiment 3")
    exp4 = load_json(exp4_path, "Experiment 4")
    exp5 = load_json(exp5_path, "Experiment 5")
    exp6 = load_json(exp6_path, "Experiment 6")

    tfidf_cfg = extract_tfidf(exp3)
    svm_cfg = extract_svm(exp4)
    imbalance_cfg = extract_imbalance(exp5)
    multiclass_cfg = extract_multiclass(exp6)

    validate_chain(
        tfidf_cfg,
        svm_cfg,
        imbalance_cfg,
        multiclass_cfg,
    )

    df, dev_ids, identity, _ = load_development_cohort()
    development = df.iloc[dev_ids]
    X_dev, y_dev = development[TEXT_COLUMN], development[LABEL_COLUMN]
    cv = cv_review_folds(development, y_dev, n_splits=CV_FOLDS, seed=RANDOM_STATE)

    print(f"Dataset       : {len(df)}")
    print(f"Development   : {len(X_dev)}")
    print("Holdout       : NOT USED")
    print(f"TF-IDF        : {tfidf_cfg}")
    print(f"SVM kernel    : {svm_cfg['kernel']}")
    print(f"SVM gamma     : {svm_cfg.get('gamma', 'scale')}")
    print(f"Exp4 C        : {svm_cfg['C']} (reference only)")
    print(f"Multiclass    : {multiclass_cfg['strategy'].upper()}")
    print(f"Imbalance     : {imbalance_cfg['method']}")
    print(f"Ambang gap    : < {GAP_THRESHOLD * 100:.0f} pp (diagnostik)")
    c_values = sorted(set(C_VALUES) | {float(svm_cfg["C"])})
    print(f"C candidates  : {c_values}")

    results = []

    for i, C in enumerate(c_values, 1):
        pipe = build_pipeline(
            tfidf_cfg=tfidf_cfg,
            svm_cfg=svm_cfg,
            imbalance_method=imbalance_cfg["method"],
            multiclass_strategy=multiclass_cfg["strategy"],
            C=C,
        )

        metrics = evaluate(pipe, X_dev, y_dev, cv)
        gap = metrics["train_cv_gap"]
        result = {
            "C": C,
            **metrics,
            "gap_percentage_points": gap * 100,
            "gap_pass": bool(gap < GAP_THRESHOLD),
        }

        results.append(result)

        print("-" * 80)
        print(f"[{i}/{len(c_values)}] C={C}")
        print(f"Train F1      : {metrics['train_f1']:.4f}")
        print(f"CV Macro F1   : {metrics['cv_f1_mean']:.4f} +/- {metrics['cv_f1_std']:.4f}")
        print(f"CV F1 Netral  : {metrics['cv_f1_netral_mean']:.4f}")
        print(f"Gap           : {gap * 100:.2f} pp")

    reference = next(row for row in results if row["C"] == svm_cfg["C"])
    best = select_diagnostic_candidate(results, reference)
    selection_status = "REFERENCE_RETAINED" if best is reference else "CANDIDATE_IMPROVED"

    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    print(
        f"{'C':>7} {'Train':>9} {'CV F1':>9} {'F1 Netral':>9} "
        f"{'Std':>9} {'Gap (pp)':>9} {'Gap < 3pp':>9}"
    )

    for r in results:
        print(
            f"{r['C']:>7.2f} "
            f"{r['train_f1']:>9.4f} "
            f"{r['cv_f1_mean']:>9.4f} "
            f"{r['cv_f1_netral_mean']:>9.4f} "
            f"{r['cv_f1_std']:>9.4f} "
            f"{r['gap_percentage_points']:>9.2f} "
            f"{'YA' if r['gap_pass'] else 'TIDAK':>9}"
        )

    print("\nC DIAGNOSTIK     :", best["C"])
    print("Status pemilihan :", selection_status)
    print("CV Macro F1      :", f"{best['cv_f1_mean']:.4f}")
    print("Train Macro F1   :", f"{best['train_f1']:.4f}")
    print("Train-CV Gap     :", f"{best['gap_percentage_points']:.2f} pp")
    print("Gap < 3 pp       :", "YA" if best["gap_pass"] else "TIDAK")

    output = {
        "experiment": "experiment_7_regularization_gap_constrained",
        "version": "FINAL",
        "gap_threshold": GAP_THRESHOLD,
        "selection_status": selection_status,
        "holdout_used_for_selection": False,
        "selection_metric": "cv_macro_f1_mean",
        "selection_constraint": "macro_f1_and_neutral_f1_at_least_reference_with_smaller_paired_gap",
        "gap_definition": "mean_paired_train_validation_macro_f1_difference",
        "only_changed_parameter": "C",
        "artifact_chain": {
            "experiment_3_source": str(exp3_path),
            "experiment_4_source": str(exp4_path),
            "experiment_5_source": str(exp5_path),
            "experiment_6_source": str(exp6_path),
            "tfidf": tfidf_cfg,
            "svm_from_experiment_4": svm_cfg,
            "imbalance_from_experiment_5": imbalance_cfg,
            "multiclass_from_experiment_6": multiclass_cfg,
            "artifact_validation": "PASS",
        },
        "locked_base_configuration": {
            "kernel": svm_cfg["kernel"],
            "gamma": svm_cfg.get("gamma", "scale"),
            "multiclass": multiclass_cfg["strategy"],
            "imbalance": imbalance_cfg["method"],
            "tfidf": tfidf_cfg,
        },
        "reference_C_from_experiment_4": svm_cfg["C"],
        "C_values": c_values,
        "best": best,
        "results": results,
        "runtime_seconds": round(time.perf_counter() - start, 4),
    }

    output["input_identity"] = identity
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    pd.DataFrame(results).to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nJSON:", OUTPUT_JSON)
    print("CSV :", OUTPUT_CSV)
    print("\n[DONE] Experiment 7 selesai.")
    print("Holdout tetap tidak digunakan untuk seleksi.")

    return output


if __name__ == "__main__":
    main()
