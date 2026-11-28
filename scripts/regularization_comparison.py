"""Uji regularisasi TF-IDF + SVM dengan nested CV pada development Stage 5."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import cross_validate

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_oof_generalization import development_folds, evaluate_fold, summarize_folds
from scripts.experiments.common import load_development_cohort
from scripts.train_final_model import build_final_pipeline
from shared.final_config import BEST_CONFIG_PATH, LABEL_COLUMN, RANDOM_STATE, TEXT_COLUMN, verify_best_config_agrees
from shared.review_split import cv_review_folds

OUTPUT_PATH = PROJECT_ROOT / "output" / "experiments" / "regularization_comparison_final.json"
CSV_OUTPUT_PATH = OUTPUT_PATH.with_name("regularization_comparison_final.csv")
INNER_FOLDS = 3


def parameter_grid() -> list[dict]:
    grid = [{}]
    for ngram, min_df, c in product(((1, 1), (1, 2)), (2, 3), (1.0, 1.5)):
        grid.append({
            "tfidf__ngram_range": ngram, "tfidf__min_df": min_df,
            "tfidf__max_features": 2000, "classifier__estimator__C": c,
        })
    for ngram, min_df, c in (((1, 3), 1, 2.0), ((1, 3), 1, 1.5), ((1, 3), 2, 1.5), ((1, 3), 2, 2.0)):
        grid.append({
            "tfidf__ngram_range": ngram, "tfidf__min_df": min_df,
            "tfidf__max_features": 2000, "classifier__estimator__C": c,
        })
    grid.append({
        "tfidf__ngram_range": (1, 2), "tfidf__min_df": 2,
        "tfidf__max_features": 2000, "classifier__estimator__C": 1.0,
        "classifier__estimator__class_weight": "balanced",
    })
    return grid


def is_improvement(candidate, baseline) -> bool:
    return (
        candidate["f1_macro"] >= baseline["f1_macro"]
        and candidate["f1_netral"] >= baseline["f1_netral"]
        and candidate["gap"] < baseline["gap"]
    )


def select_on_development(estimator, X, y, seed, reviews=None):
    frame = pd.DataFrame(index=y.index) if reviews is None else reviews
    cv = cv_review_folds(frame, y, n_splits=INNER_FOLDS, seed=seed)
    scoring = {
        "f1_macro": "f1_macro",
        "f1_netral": make_scorer(f1_score, labels=["netral"], average="macro", zero_division=0),
    }
    rows = []
    for params in parameter_grid():
        scores = cross_validate(clone(estimator).set_params(**params), X, y, cv=cv, scoring=scoring,
                                return_train_score=True, n_jobs=1, error_score="raise")
        rows.append({
            "parameters": params, "f1_macro": float(scores["test_f1_macro"].mean()),
            "f1_netral": float(scores["test_f1_netral"].mean()),
            "gap": float((scores["train_f1_macro"] - scores["test_f1_macro"]).mean()),
        })
    baseline = rows[0]
    eligible = [row for row in rows[1:] if is_improvement(row, baseline)]
    selected = max(eligible, key=lambda row: (row["f1_macro"], row["f1_netral"], -row["gap"]), default=baseline)
    return selected, rows


def comparison_metrics(result):
    expert = result["expert_oof"]
    return {
        "f1_macro": result["oof"]["f1_macro"],
        "f1_netral": result["oof"]["per_class"]["netral"]["f1-score"],
        "gap": result["cv"]["paired_train_validation_gap_mean"],
        "expert_f1_macro": expert["f1_macro"] if expert else None,
        "expert_f1_netral": expert["per_class"]["netral"]["f1-score"] if expert else None,
    }


def main() -> int:
    lock = verify_best_config_agrees()
    dataset, dev_ids, identity, _ = load_development_cohort()
    development = dataset.iloc[dev_ids]
    X, y = development[TEXT_COLUMN], development[LABEL_COLUMN]
    baseline = build_final_pipeline()
    estimates = {mode: np.full(len(X), None, dtype=object) for mode in ("baseline", "regularized")}
    folds = {mode: [] for mode in estimates}
    searches = []

    print("NESTED CV - REGULARISASI MODEL TERKUNCI")
    print(f"Development={len(X):,} | holdout disisihkan={identity['holdout_rows']:,} | kandidat={len(parameter_grid())}")
    for number, (train, validation) in enumerate(development_folds(y, development), start=1):
        selected, grid_scores = select_on_development(
            baseline, X.iloc[train], y.iloc[train], RANDOM_STATE + number, development.iloc[train],
        )
        searches.append({"fold": number, "selected": selected, "inner_cv": grid_scores})
        for mode, estimator in (
            ("baseline", baseline), ("regularized", clone(baseline).set_params(**selected["parameters"])),
        ):
            pred, _, metrics = evaluate_fold(estimator, X, y, train, validation)
            estimates[mode][validation] = pred
            folds[mode].append({"fold": number, **metrics})
        print(f"Fold {number}: baseline={folds['baseline'][-1]['f1_macro']:.4f} | "
              f"kandidat={folds['regularized'][-1]['f1_macro']:.4f} | pilihan={selected['parameters']}")

    if any(pd.isna(predictions).any() for predictions in estimates.values()):
        raise RuntimeError("Prediksi OOF tidak lengkap.")
    comparisons = {mode: summarize_folds(development, estimates[mode], folds[mode]) for mode in estimates}
    before, after = (comparison_metrics(comparisons[mode]) for mode in estimates)
    selected, full_development_scores = select_on_development(baseline, X, y, RANDOM_STATE, development)
    confirmed = (
        bool(selected["parameters"]) and is_improvement(after, before)
        and before["expert_f1_macro"] is not None
        and after["expert_f1_macro"] >= before["expert_f1_macro"]
        and after["expert_f1_netral"] >= before["expert_f1_netral"]
    )

    run_dir = OUTPUT_PATH.parent / "runs" / f"{datetime.now():%Y%m%d_%H%M%S_%f}_regularization"
    run_dir.mkdir(parents=True)
    candidate_path = None
    if selected["parameters"]:
        candidate = clone(baseline).set_params(**selected["parameters"]).fit(X, y)
        candidate.wayground_preprocessing_version_ = development["preprocessing_version"].iloc[0]
        candidate.wayground_dataset_sha256_ = identity["dataset_sha256"]
        candidate_path = run_dir / "candidate_pipeline.joblib"
        joblib.dump(candidate, candidate_path)

    result = {
        "experiment": "nested_regularization_development",
        "input_identity": identity,
        "source": str(BEST_CONFIG_PATH),
        "baseline_configuration": lock["model"],
        "methodology": {
            "outer_cv": "shared_stratified_folds", "inner_cv_folds": INNER_FOLDS,
            "selection_rule": "higher_macro_f1_with_baseline_neutral_f1_and_smaller_gap",
            "holdout_used": False,
            "confirmation": "outer_macro_f1_neutral_f1_and_expert_oof_guard",
        },
        "comparisons": comparisons,
        "inner_search_by_fold": searches,
        "full_development_search": full_development_scores,
        "full_development_selected": selected,
        "candidate_confirmed_on_outer_cv": confirmed,
        "candidate_pipeline": str(candidate_path) if candidate_path else None,
    }
    payload = json.dumps(result, indent=2, ensure_ascii=False)
    OUTPUT_PATH.write_text(payload, encoding="utf-8")
    (run_dir / OUTPUT_PATH.name).write_text(payload, encoding="utf-8")
    table = pd.DataFrame([{"mode": name, **comparison_metrics(value)} for name, value in comparisons.items()])
    table.to_csv(CSV_OUTPUT_PATH, index=False, encoding="utf-8-sig")
    table.to_csv(run_dir / CSV_OUTPUT_PATH.name, index=False, encoding="utf-8-sig")
    for name, value in comparisons.items():
        print(name, comparison_metrics(value))
    print(f"Kandidat memenuhi pembanding OOF: {confirmed}")
    print(f"Laporan: {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
