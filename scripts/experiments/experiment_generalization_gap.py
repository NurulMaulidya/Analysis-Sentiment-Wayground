"""Uji target gap TF-IDF + SVM melalui nested CV pada development Stage 5."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from pipeline.run_pipeline import STAGE5_HOLDOUT, read_auto, sha256
from scripts.evaluate_oof_generalization import development_folds, macro_metrics, operational_metrics, summarize_folds
from scripts.experiments.common import load_development_cohort
from scripts.regularization_comparison import comparison_metrics
from scripts.train_final_model import EXPECTED_CLASSES, build_final_pipeline, build_vectorizer
from shared.final_config import LABEL_COLUMN, OUTPUT_DIR, RANDOM_STATE, TEXT_COLUMN, verify_best_config_agrees
from shared.model_input import has_model_features
from shared.review_split import cv_review_folds

TARGET_GAP = 0.03
INNER_FOLDS = 3
QUALITY_METRICS = ("f1_macro", "f1_netral", "expert_f1_macro", "expert_f1_netral")


@dataclass(frozen=True)
class Features:
    name: str
    min_df: int
    analyzer: str = "word"
    dimensions: int = 0

    def build(self):
        word = TfidfVectorizer(min_df=self.min_df, ngram_range=(1, 3), max_features=2000,
                               max_df=0.9, sublinear_tf=True)
        char = TfidfVectorizer(min_df=self.min_df, analyzer="char_wb", ngram_range=(2, 4),
                               max_features=2500, sublinear_tf=True)
        if self.analyzer in ("both", "word-char-projected"):
            if self.analyzer == "word-char-projected":
                char = Pipeline([("tfidf", char), ("svd", TruncatedSVD(48, random_state=RANDOM_STATE)),
                                 ("normalize", Normalizer())])
            vectorizer = FeatureUnion([("word", word), ("char", char)], transformer_weights={"char": 0.5})
        else:
            vectorizer = char if self.analyzer == "char" else word
        if self.dimensions:
            return Pipeline([
                ("vectorizer", vectorizer),
                ("svd", TruncatedSVD(self.dimensions, n_iter=5, random_state=RANDOM_STATE)),
                ("normalize", Normalizer()),
            ])
        return vectorizer


FEATURES = {spec.name: spec for spec in (
    Features("word-min2", 2), Features("word-min5", 5), Features("word-min10", 10),
    Features("char-min3", 3, "char"), Features("char-min8", 8, "char"),
    Features("word-char-min3", 3, "both"),
    Features("word-char-min5", 5, "both"), Features("word-char-projected", 3, "word-char-projected"),
    Features("word-svd24", 2, dimensions=24), Features("word-svd64", 2, dimensions=64),
    Features("char-svd24", 3, "char", 24), Features("word-char-svd64", 3, "both", 64),
)}
OPTIONS = ((0.02, "balanced", 1.0), (0.10, "balanced", 1.0), (0.30, None, 1.0),
           (0.30, "balanced", 1.0), (1.0, None, 1.0))
EXPERT_OPTIONS = ((0.05, "balanced", 2.5), (0.10, "balanced", 2.5), (0.20, "balanced", 2.5))
EXTRA_PROFILES = {"word-char-min5", "word-char-projected"}
BASELINE = ("baseline", None, None, 1.0)


def build_pipeline(config):
    profile, c, class_weight, _ = config
    if config == BASELINE:
        return build_final_pipeline()
    return Pipeline([
        ("tfidf", FEATURES[profile].build()),
        ("classifier", LinearSVC(C=c, class_weight=class_weight, dual="auto", max_iter=8000,
                                 random_state=RANDOM_STATE)),
    ])


def compare_quality(candidate, baseline, keys=QUALITY_METRICS):
    return all(baseline[key] is not None and candidate[key] is not None
               and candidate[key] >= baseline[key] for key in keys)


def target_met(candidate, baseline):
    return (compare_quality(candidate, baseline)
            and candidate["absolute_gap"] < TARGET_GAP and abs(candidate["train_oof_gap"]) < TARGET_GAP
            and candidate["coverage"] >= baseline["coverage"])


def inner_folds(development, seed):
    labels = development[LABEL_COLUMN]
    label_source = labels + "|" + development["label_source"]
    strata = label_source if label_source.value_counts().min() >= INNER_FOLDS else labels
    return cv_review_folds(development, strata, n_splits=INNER_FOLDS, seed=seed)


def measure_fold(classifier, train_matrix, valid_matrix, train_y, valid_y, **fit_params):
    classifier.fit(train_matrix, train_y, **fit_params)
    predicted = classifier.predict(valid_matrix)
    validation_f1 = f1_score(valid_y, predicted, labels=EXPECTED_CLASSES, average="macro", zero_division=0)
    training_f1 = f1_score(train_y, classifier.predict(train_matrix), labels=EXPECTED_CLASSES,
                           average="macro", zero_division=0)
    return predicted, training_f1, validation_f1


def scan(development, folds, *, expanded):
    texts = development[TEXT_COLUMN].to_numpy()
    labels = development[LABEL_COLUMN].to_numpy()
    expert = development["label_source"].eq("Expert").to_numpy()
    results = []
    profiles = FEATURES if expanded else [name for name in FEATURES if name not in EXTRA_PROFILES]
    for profile in ("baseline", *profiles):
        options = ((None, None, 1.0),) if profile == "baseline" else OPTIONS
        if expanded and profile in EXTRA_PROFILES | {"word-char-min3"}:
            options += EXPERT_OPTIONS
        predictions = [np.empty(len(texts), dtype=object) for _ in options]
        gaps = [[] for _ in options]
        covered = np.zeros(len(texts), dtype=bool)
        for train, valid in folds:
            vectorizer = build_vectorizer() if profile == "baseline" else FEATURES[profile].build()
            tr = vectorizer.fit_transform(texts[train])
            va = vectorizer.transform(texts[valid])
            covered[valid] = has_model_features(va)
            for index, option in enumerate(options):
                classifier = build_pipeline((profile, *option)).named_steps["classifier"]
                params = fit_weights(expert[train], option[-1])
                predicted, train_f1, validation_f1 = measure_fold(classifier, tr, va, labels[train], labels[valid], **params)
                predictions[index][valid] = predicted
                gaps[index].append(train_f1 - validation_f1)
        for option, predicted, paired in zip(options, predictions, gaps):
            overall = macro_metrics(labels, predicted)
            gold = macro_metrics(labels[expert], predicted[expert]) if expert.any() else None
            results.append({
                "config": (profile, *option), "f1_macro": overall["f1_macro"],
                "f1_netral": overall["per_class"]["netral"]["f1-score"],
                "expert_f1_macro": gold["f1_macro"] if gold else None,
                "expert_f1_netral": gold["per_class"]["netral"]["f1-score"] if gold else None,
                "gap": float(np.mean(paired)), "absolute_gap": float(np.mean(np.abs(paired))),
                "coverage": float(covered.mean()),
            })
    return results


def select(results):
    baseline = results[0]
    minimum_quality = [row for row in results[1:] if (
        compare_quality(row, baseline, QUALITY_METRICS[:2])
        and row["absolute_gap"] < baseline["absolute_gap"] and row["coverage"] >= baseline["coverage"]
    )]
    quality = [row for row in minimum_quality if compare_quality(row, baseline)]
    eligible = quality or minimum_quality
    return min(eligible, key=lambda row: (row["absolute_gap"], -row["f1_macro"]), default=baseline)


def fit_weights(expert, expert_weight):
    return {} if expert_weight == 1.0 else {"sample_weight": np.where(expert, expert_weight, 1.0)}


def evaluate(development, config, train, valid):
    pipeline = build_pipeline(config)
    x, y = development[TEXT_COLUMN], development[LABEL_COLUMN]
    vectorizer = pipeline.named_steps["tfidf"]
    tr = vectorizer.fit_transform(x.iloc[train])
    va = vectorizer.transform(x.iloc[valid])
    expert = development["label_source"].iloc[train].eq("Expert")
    predicted, train_f1, valid_f1 = measure_fold(
        pipeline.named_steps["classifier"], tr, va, y.iloc[train], y.iloc[valid], **fit_weights(expert, config[-1]),
    )
    return predicted, has_model_features(va), {
        "train_size": len(train), "validation_size": len(valid), "train_f1_macro": train_f1,
        "train_validation_gap": train_f1 - valid_f1, **macro_metrics(y.iloc[valid], predicted),
    }


def check_partition(development, holdout):
    overlap = {}
    for column in ("reviewId", TEXT_COLUMN):
        held_ids = set(holdout[column].str.strip()) - {""}
        dev_ids = set(development[column].str.strip()) - {""}
        overlap[column] = len(dev_ids & held_ids)
    if any(overlap.values()):
        raise ValueError(f"Split kanonik memiliki kunci atau teks lintas partisi: {overlap}.")
    return overlap


def run(*, expanded=False):
    verify_best_config_agrees()
    dataset, indices, identity, _ = load_development_cohort()
    dev = dataset.iloc[indices]
    overlap = check_partition(dev, read_auto(STAGE5_HOLDOUT, keep_default_na=False))
    source = dev["label_source"].eq("Expert").to_numpy()
    expert_support = dict(Counter(dev.loc[source, LABEL_COLUMN]))
    audit = {"exact_overlap_with_holdout": overlap, "expert_label_support": expert_support,
             "label_sources": dev["label_source"].value_counts().to_dict()}
    predictions = {name: np.empty(len(dev), dtype=object) for name in ("baseline", "candidate")}
    covered = {name: np.zeros(len(dev), dtype=bool) for name in predictions}
    summaries = {name: [] for name in predictions}
    search = []
    print(f"Target gap < {TARGET_GAP:.0%} | development={len(dev)} | audit={audit}", flush=True)
    for number, (train, valid) in enumerate(development_folds(dev[LABEL_COLUMN], dev), start=1):
        inner = dev.iloc[train]
        scores = scan(inner, inner_folds(inner, RANDOM_STATE + number), expanded=expanded)
        chosen = select(scores)
        search.append({"fold": number, "selected": chosen, "inner_cv": scores})
        for mode, config in (("baseline", BASELINE), ("candidate", chosen["config"])):
            pred, coverage, metrics = evaluate(dev, config, train, valid)
            predictions[mode][valid] = pred
            covered[mode][valid] = coverage
            summaries[mode].append({"fold": number, **metrics})
        print(f"Fold {number} | {chosen['config']} | gap={summaries['candidate'][-1]['train_validation_gap']:.2%} "
              f"| F1={summaries['candidate'][-1]['f1_macro']:.2%}", flush=True)

    full_scores = scan(dev, inner_folds(dev, RANDOM_STATE), expanded=expanded)
    selected = select(full_scores)
    run_dir = OUTPUT_DIR / "runs" / f"{datetime.now():%Y%m%d_%H%M%S_%f}_target_gap"
    run_dir.mkdir(parents=True)
    results = {}
    for mode, config in (("baseline", BASELINE), ("candidate", selected["config"])):
        if pd.isna(predictions[mode]).any():
            raise RuntimeError("Prediksi OOF tidak lengkap.")
        weights = {f"classifier__{key}": value for key, value in fit_weights(source, config[-1]).items()}
        model = build_pipeline(config).fit(dev[TEXT_COLUMN], dev[LABEL_COLUMN], **weights)
        train_score = macro_metrics(dev[LABEL_COLUMN], model.predict(dev[TEXT_COLUMN]))["f1_macro"]
        summary = summarize_folds(dev, predictions[mode], summaries[mode])
        results[mode] = {
            **comparison_metrics(summary),
            "absolute_gap": float(np.mean([abs(row["train_validation_gap"]) for row in summaries[mode]])),
            "train_oof_gap": train_score - summary["oof"]["f1_macro"],
            "train_f1_macro": train_score,
            **operational_metrics(dev, predictions[mode], covered[mode]),
            "details": summary,
        }
        if mode == "candidate" and config != BASELINE:
            model.wayground_preprocessing_version_ = dev["preprocessing_version"].iloc[0]
            model.wayground_dataset_sha256_ = identity["dataset_sha256"]
            joblib.dump(model, run_dir / "candidate_pipeline.joblib")

    passed = (selected["config"] != BASELINE and set(expert_support) == set(EXPECTED_CLASSES)
              and target_met(results["candidate"], results["baseline"]))
    annotation_rows = export_annotation_batch(dev, source, predictions, covered, run_dir)
    report = {
        "input_identity": identity, "audit": audit, "target_gap": TARGET_GAP,
        "holdout_used_for_selection": False,
        "search_space": "expanded_with_expert_weights" if expanded else "base_features_and_regularization",
        "outer_search": search, "full_development_selection": selected, "full_development_search": full_scores,
        "summary": results, "target_met": passed, "candidate_for_inference": False,
        "protocol": "nested development with fixed baseline, paired fold scores, and expert validation guards",
        "abstentions_scored_as_errors_in_operational_oof": True,
        "annotation_rows": annotation_rows,
        "profiles": {name: vars(spec) for name, spec in FEATURES.items()},
        "candidate_options": ["feature_profile", "C", "class_weight", "expert_label_weight"],
        "candidate_sha256": sha256(run_dir / "candidate_pipeline.joblib") if selected["config"] != BASELINE else None,
    }
    path = run_dir / "generalization_gap.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame([{"model": name, **{key: value for key, value in row.items() if not isinstance(value, dict)}}
                  for name, row in results.items()]).to_csv(run_dir / "generalization_gap.csv", encoding="utf-8-sig", index=False)
    for name, row in results.items():
        expert_neutral = row["expert_f1_netral"]
        expert_display = f"{expert_neutral:.2%}" if expert_neutral is not None else "tidak tersedia"
        print(f"{name} | gap={row['gap'] * 100:.2f} pp | Macro F1 OOF={row['f1_macro']:.2%} "
              f"| F1 Netral pakar={expert_display} | cakupan={row['coverage']:.2%}")
    print(f"Target terpenuhi: {passed}\nLaporan: {path}")


def export_annotation_batch(development, expert, predictions, covered, run_dir):
    rows = development[["reviewId", "content"]].copy()
    rows = rows.rename(columns={"content": "Ulasan Asli"})
    rows["Label"] = ""
    rows["without_features"] = ~covered["baseline"]
    rows["disagreement"] = predictions["baseline"] != predictions["candidate"]
    rows["lexicon_neutral"] = development[LABEL_COLUMN].eq("netral")
    candidates = rows.loc[~expert & rows[["without_features", "disagreement", "lexicon_neutral"]].any(axis=1)]
    priorities = ["without_features", "disagreement", "lexicon_neutral"]
    batches = [candidates.loc[candidates[column]].drop_duplicates("reviewId").head(40) for column in priorities]
    batch = pd.concat(batches).loc[lambda x: ~x.index.duplicated()].sample(frac=1, random_state=RANDOM_STATE)
    batch[["reviewId", "Ulasan Asli", "Label"]].to_csv(run_dir / "anotasi_prioritas_development.csv", index=False, encoding="utf-8-sig")
    return len(batch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", action="store_true", help="Uji juga bobot pakar dan fitur campuran tambahan.")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(expanded=args.expanded)
