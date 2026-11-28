import pandas as pd
import pytest

from scripts import learning_curve_analysis as curve
from shared.review_split import shared_review_ids


def test_learning_curve_uses_the_same_grouped_validation_folds_for_every_size(monkeypatch):
    development = pd.DataFrame({
        "reviewId": [f"id{row // 2}" for row in range(60)],
        "processed_text": [f"ulasan {row}" for row in range(60)],
        "sentiment_label_final": [curve.EXPECTED_CLASSES[(row // 2) % 3] for row in range(60)],
    })
    calls = []

    def evaluate(estimator, texts, labels, train, validation):
        assert set(train).isdisjoint(validation)
        assert not shared_review_ids(development.iloc[train], development.iloc[validation])
        assert set(labels.iloc[train]) == set(curve.EXPECTED_CLASSES)
        calls.append((len(train), tuple(validation)))
        return None, None, {
            "train_f1_macro": 0.9, "f1_macro": 0.8, "train_validation_gap": 0.1,
            "accuracy": 0.85, "per_class": {"netral": {"f1-score": 0.7}},
        }

    monkeypatch.setattr(curve, "evaluate_fold", evaluate)

    results = curve.evaluate_learning_curve(development, curve.build_pipeline(), fractions=(0.20, 0.60, 1.0))

    n_folds = curve.CV_FOLDS
    folds = [validation for _, validation in calls[:n_folds]]
    assert sorted(index for fold in folds for index in fold) == list(development.index)
    for index, result in enumerate(results):
        current = calls[index * n_folds:(index + 1) * n_folds]
        assert [validation for _, validation in current] == folds
        assert all(row["train_rows"] == int(row["training_pool_rows"] * result["train_fraction_of_fold"])
                   for row in result["fold_results"])
        assert result["cv_error_rate_mean"] == pytest.approx(0.15)
        assert result["train_cv_gap_pp"] == pytest.approx(10)
