import json

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from pipeline import run_pipeline
from pipeline.run_pipeline import STAGE5_DEV, STAGE5_HOLDOUT, read_auto
from scripts.experiment_config_loader import _normalize_tfidf, _read_tfidf_cv
from scripts.experiments.common import (
    experiment_identity, load_canonical_dataset, load_experiment_artifact, make_fixed_split,
)
from scripts.experiments.run_experiment_final import validate_output_files
from scripts.experiments import experiment_1_split, experiment_2_threshold, experiment_7_regularization
from scripts.experiments.experiment_generalization_gap import target_met
from scripts.evaluate_oof_generalization import operational_metrics
from scripts.regularization_comparison import is_improvement
from pipeline.integrate_expert_labels import match_expert_labels, normalize_text
from pipeline.labeling import label_stage3
from shared.preprocessing import preprocess_dataframe
from shared.final_config import LABEL_COLUMN
from shared.model_input import has_model_features
from shared.review_split import cv_review_folds, rebind_review_split, shared_review_ids, split_review_rows


def test_expert_matching_separates_verified_links_scraping_exclusions_and_unknown():
    stage3 = pd.DataFrame({
        "reviewId": ["id1", "id2"],
        "content": ["aplikasinya sangat membantu", "scor tidak muncul"],
        "sentiment_label_inset": ["Positif", "Netral"],
    })
    expert = pd.DataFrame({
        "No": [1, 2, 3, 4, 5],
        "Ulasan Asli": ["Aplikasinya sangat membantu", "score tidak muncul", "keeps crashing", "score masih muncul", "materinya lengkap"],
        "Label": ["Positif", "Negatif", "Negatif", "Netral", "Positif"],
    })
    links = {
        ("2", normalize_text("score tidak muncul")): {
            "review_id": "id2", "stage3_text": "scor tidak muncul", "reason": "Varian ejaan",
        },
        ("4", normalize_text("score masih muncul")): {
            "review_id": "id2", "stage3_text": "scor masih muncul", "reason": "Varian ejaan",
        },
    }
    scraping = pd.DataFrame([
        {"content": "keeps crashing", "status": "DROP_LANGUAGE", "reason": "Bahasa Inggris", "reviewId": "id3"},
        {"content": "materinya lengkap", "status": "DROP_LANGUAGE", "reason": "Bahasa", "reviewId": "id4"},
        {"content": "materinya lengkap", "status": "KEEP_FINAL", "reason": "", "reviewId": "id5"},
    ])

    final, audit, summary = match_expert_labels(stage3, expert, review_links=links, scraping_audit=scraping)

    assert final["sentiment_label_final"].tolist() == ["Positif", "Negatif"]
    assert audit["match_status"].tolist() == ["Matched", "Matched", "Excluded by scraping", "Unmatched", "Unmatched"]
    assert audit.loc[1, "stage3_review_id"] == "id2"
    assert audit.loc[1, "stage3_text"] == "scor tidak muncul"
    assert audit.loc[2, "scraping_review_id"] == "id3"
    assert audit.loc[2, "match_detail"] == "Bahasa Inggris"
    assert audit.loc[2, "language_review_result"] == "Belum ditinjau"
    assert audit.loc[2, "scraping_language_score"] == ""
    assert summary["matched_expert_count"] == 2
    assert summary["matching"]["matched_verified_link"] == 1
    assert summary["scraping_exclusions"] == {"DROP_LANGUAGE": 1}


def test_expert_language_review_requires_the_audited_id_and_text():
    stage3 = pd.DataFrame({
        "reviewId": ["kept"], "content": ["sangat membantu"], "sentiment_label_inset": ["Positif"],
    })
    expert = pd.DataFrame({
        "Ulasan Asli": ["I like this aplikasi", "great application", "selalu macet"],
        "Label": ["Positif", "Positif", "Negatif"],
    })
    scraping = pd.DataFrame({
        "content": expert["Ulasan Asli"],
        "status": ["DROP_LANGUAGE", "DROP_LANGUAGE", "DROP_PERIOD"],
        "reason": ["Validasi bahasa", "Validasi bahasa", "Di luar periode"],
        "reviewId": ["mixed", "en-new", "out-of-period"],
        "language_detected": ["en_heuristic", "en", "id"],
        "language_confidence": [0.8, 0.99, 0.99],
    })
    reviews = {
        ("mixed", normalize_text("I like this aplikasi")): ("Campuran, dominan Inggris", "Klausa utama bahasa Inggris"),
        ("en-old", normalize_text("great application")): ("Inggris", "ID berbeda"),
        ("en-new", normalize_text("great app")): ("Inggris", "Teks berbeda"),
    }

    final, audit, summary = match_expert_labels(
        stage3, expert, review_links={}, scraping_audit=scraping, language_reviews=reviews,
    )

    assert final["sentiment_label_final"].tolist() == ["Positif"]
    assert audit["scraping_language_detected"].tolist() == ["en_heuristic", "en", ""]
    assert audit["scraping_language_score"].tolist() == ["0.8", "0.99", ""]
    assert audit["language_review_result"].tolist() == ["Campuran, dominan Inggris", "Belum ditinjau", ""]
    assert audit["language_review_evidence"].tolist() == ["Klausa utama bahasa Inggris", "", ""]
    assert summary["language_review_counts"] == {"Campuran, dominan Inggris": 1, "Belum ditinjau": 1}


def test_expert_matching_rejects_two_annotations_for_one_review():
    stage3 = pd.DataFrame({"reviewId": ["id1"], "content": ["sangat membantu"], "sentiment_label_inset": ["Positif"]})
    expert = pd.DataFrame({"No": [1, 2], "Ulasan Asli": ["sangat membantu", "sangat membantu"], "Label": ["Positif", "Netral"]})
    with pytest.raises(ValueError, match="nomor 2.*sudah dipasangkan"):
        match_expert_labels(stage3, expert, review_links={})


def test_expert_matching_distinguishes_versions_of_the_same_review_id():
    stage3 = pd.DataFrame({
        "reviewId": ["id1", "id1"],
        "content": ["sangat membantu", "sekarang sering macet"],
        "sentiment_label_inset": ["Positif", "Netral"],
    })
    expert = pd.DataFrame({
        "Review ID": ["id1", "id1"],
        "Ulasan Asli": ["sekarang sering macet", "sekarang sering error"],
        "Label": ["Negatif", "Negatif"],
    })

    final, audit, summary = match_expert_labels(stage3, expert, review_links={})

    assert final["sentiment_label_final"].tolist() == ["Positif", "Negatif"]
    assert audit["match_status"].tolist() == ["Matched", "Ambiguous Review ID"]
    assert summary["matching"]["matched_review_id"] == 1


def test_experiments_reuse_stage5_split():
    dataset, text_column, label_column = load_canonical_dataset()
    development, holdout, _, _ = make_fixed_split(dataset, text_column, label_column)
    assert development.index.tolist() == read_auto(STAGE5_DEV)["dataset_index"].tolist()
    assert holdout.index.tolist() == read_auto(STAGE5_HOLDOUT)["dataset_index"].tolist()
    assert set(development).isdisjoint(holdout)


def test_experiment_chain_rejects_result_from_another_split(tmp_path):
    path = tmp_path / "experiment_3_tfidf_results.json"
    path.write_text(json.dumps({"input_identity": {"development_sha256": "old"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="dataset atau split berbeda"):
        load_experiment_artifact(path, "Eksperimen 3")

    identity = experiment_identity()
    path.write_text(json.dumps({"input_identity": identity}), encoding="utf-8")
    csv_path = tmp_path / "experiment_3_tfidf_results.csv"
    with pytest.raises(RuntimeError, match="tidak lengkap"):
        validate_output_files(3, tmp_path, identity)
    csv_path.write_text("config,score\n1,0.8\n", encoding="utf-8")
    assert validate_output_files(3, tmp_path, identity) == [path, csv_path]


def test_tfidf_cv_is_reported_only_for_a_matching_configuration():
    locked = {"max_features": 3000, "ngram_range": [1, 1], "sublinear_tf": True, "min_df": 1, "max_df": 0.9}
    best = {**locked, "cv_f1_mean": 0.84, "cv_f1_std": 0.02}
    selected = _normalize_tfidf(locked)
    assert _read_tfidf_cv({"locked_tfidf": locked, "best": best}, selected) == (0.84, 0.02)
    best["min_df"] = 2
    assert _read_tfidf_cv({"locked_tfidf": locked, "best": best}, selected) == (None, None)


def test_regularization_requires_validation_quality_as_well_as_a_smaller_gap():
    baseline = {"f1_macro": 0.83, "f1_netral": 0.72, "gap": 0.15}
    assert not is_improvement({"f1_macro": 0.27, "f1_netral": 0.0, "gap": 0.01}, baseline)
    assert not is_improvement({"f1_macro": 0.85, "f1_netral": 0.70, "gap": 0.10}, baseline)
    assert is_improvement({"f1_macro": 0.85, "f1_netral": 0.74, "gap": 0.10}, baseline)


def test_experiment_7_keeps_reference_when_only_underfit_models_have_small_gap():
    reference = {"cv_f1_mean": 0.84, "cv_f1_netral_mean": 0.76, "train_cv_gap": 0.15}
    underfit = {"cv_f1_mean": 0.27, "cv_f1_netral_mean": 0.0, "train_cv_gap": 0.01}
    improved = {"cv_f1_mean": 0.86, "cv_f1_netral_mean": 0.78, "train_cv_gap": 0.10}
    select = experiment_7_regularization.select_diagnostic_candidate
    assert select([reference, underfit], reference) is reference
    assert select([reference, underfit, improved], reference) is improved


def test_review_versions_do_not_cross_partitions_or_folds_after_relabeling():
    frame = pd.DataFrame([
        {"reviewId": f"{label}{n}", "content": f"{label} versi {n}-{version}", LABEL_COLUMN: label}
        for label in ("negatif", "netral", "positif") for n in range(10) for version in range(2)
    ])
    dev, holdout, method = split_review_rows(frame, frame[LABEL_COLUMN], test_size=0.2, seed=42, stratify=True)
    assert method == "StratifiedGroupKFold"
    assert not shared_review_ids(dev, holdout)
    for train, valid in cv_review_folds(dev, dev[LABEL_COLUMN], n_splits=3, seed=42):
        assert not shared_review_ids(dev.iloc[train], dev.iloc[valid])
    relabeled = frame.assign(**{LABEL_COLUMN: "netral"}).iloc[::-1].reset_index(drop=True)
    new_dev, new_holdout = rebind_review_split(relabeled, dev, holdout)
    assert new_dev["content"].tolist() == dev["content"].tolist()
    assert new_holdout["content"].tolist() == holdout["content"].tolist()
    assert new_dev[LABEL_COLUMN].eq("netral").all()


def test_stage5_reads_new_labels_with_the_original_holdout_membership(tmp_path, monkeypatch):
    for name in ("STAGE3_FINAL", "STAGE5_DEV", "STAGE5_HOLDOUT", "STAGE5_META"):
        monkeypatch.setattr(run_pipeline, name, tmp_path / getattr(run_pipeline, name).name)
    monkeypatch.setattr(run_pipeline, "validate_final_dataset", lambda _: None)
    frame = pd.DataFrame({
        "reviewId": [f"id{i}" for i in range(60)], "content": [f"ulasan {i}" for i in range(60)],
        LABEL_COLUMN: ["Positif", "Netral", "Negatif"] * 20,
    })
    run_pipeline.save_csv(frame, run_pipeline.STAGE3_FINAL)
    dev, holdout = run_pipeline.stage5_split(False)
    revised = frame.iloc[::-1].reset_index(drop=True)
    revised[LABEL_COLUMN] = revised[LABEL_COLUMN].map({"Positif": "Netral", "Netral": "Negatif", "Negatif": "Positif"})
    run_pipeline.save_csv(revised, run_pipeline.STAGE3_FINAL)
    new_dev, new_holdout = run_pipeline.stage5_split(False)
    assert new_dev["reviewId"].tolist() == dev["reviewId"].tolist()
    assert new_holdout["reviewId"].tolist() == holdout["reviewId"].tolist()
    assert new_dev[LABEL_COLUMN].tolist() == revised.iloc[new_dev["dataset_index"]][LABEL_COLUMN].tolist()


def test_rebind_keeps_holdout_membership_when_cleaning_changes():
    old = pd.DataFrame({"reviewId": ["train", "dropped", "test"], "content": ["bagus", "bgus", "macet"]})
    revised = pd.DataFrame({"reviewId": ["test", "new", "train", "test"],
                            "content": ["macet", "selamat", "bagus", "masih macet"]})

    dev, holdout = rebind_review_split(revised, old.iloc[:2], old.iloc[2:], allow_cleaning_changes=True)

    assert dev["reviewId"].tolist() == ["train", "new"]
    assert holdout["content"].tolist() == ["macet", "masih macet"]
    assert not shared_review_ids(dev, holdout)


def test_gap_target_rejects_underfitting_and_hidden_negative_fold_gaps():
    quality = {"f1_macro": 0.83, "f1_netral": 0.74, "expert_f1_macro": 0.72, "expert_f1_netral": 0.43, "coverage": 0.92}
    below_target = {**quality, "absolute_gap": 0.02, "train_oof_gap": 0.01}
    assert target_met(below_target, quality)
    assert not target_met({**below_target, "absolute_gap": 0.03}, quality)
    assert not target_met({**below_target, "train_oof_gap": -0.04}, quality)
    assert not target_met({**below_target, "expert_f1_netral": 0.42}, quality)


def test_operational_metrics_count_abstentions_as_errors_for_dense_and_sparse_inputs():
    features = np.array([[1.0], [0.0], [-0.5]])
    for matrix in (features, csr_matrix(features)):
        represented = has_model_features(matrix)
        np.testing.assert_array_equal(represented, [True, False, True])
        development = pd.DataFrame({LABEL_COLUMN: ["negatif", "netral", "positif"], "label_source": ["Expert"] * 3})
        report = operational_metrics(development, development[LABEL_COLUMN].to_numpy(), represented)
        assert report["oov_rows"] == 1
        assert report["operational_oof"]["accuracy"] == pytest.approx(2 / 3)
        assert report["operational_expert_oof"]["per_class"]["netral"]["recall"] == 0


def test_split_ratios_share_development_validation_folds(monkeypatch):
    data = pd.DataFrame({
        "processed_text": [f"ulasan {i}" for i in range(60)],
        "sentiment_label_final": ["positif", "netral", "negatif"] * 20,
    })
    validation_folds = []

    def score(model, X, y, *, cv, **kwargs):
        validation_folds.append([validation.tolist() for _, validation in cv])
        assert all(set(train).isdisjoint(validation) for train, validation in cv)
        return np.full(len(cv), 0.8)

    monkeypatch.setattr(experiment_1_split, "cross_val_score", score)
    result = experiment_1_split.run_split_experiment(
        data, "processed_text", "sentiment_label_final", None,
        {"dataset_rows": 75, "holdout_rows": 15}, {},
    )
    assert validation_folds[0] == validation_folds[1] == validation_folds[2]
    assert sorted(sum(validation_folds[0], [])) == list(range(60))
    assert [row["train_samples_per_fold"][0] for row in result["results"]] == [33, 38, 43]


def test_threshold_selection_ignores_holdout_expert_labels():
    reviews = pd.DataFrame({
        "reviewId": [f"id{i}" for i in range(6)],
        "content": ["bagus", "untuk ujian kelas", "buruk", "seru", "materi sekolah", "error"],
    })
    dataset = label_stage3(preprocess_dataframe(reviews, show_progress=False, include_metadata=True))
    expert = pd.DataFrame({"Ulasan Asli": reviews["content"], "Label": ["Positif", "Netral", "Negatif"] * 2})
    before = experiment_2_threshold.run_threshold_experiment(dataset, [0, 1, 2], expert, {})
    expert.loc[3:, "Label"] = ["Negatif", "Positif", "Netral"]
    after = experiment_2_threshold.run_threshold_experiment(dataset, [0, 1, 2], expert, {})

    assert before == after
    assert after["configuration"]["active_stage3_threshold"] == 0.0
    assert after["dataset"]["expert_holdout_rows_excluded"] == 3
    assert after["expert_validation"]["n"] == 3
