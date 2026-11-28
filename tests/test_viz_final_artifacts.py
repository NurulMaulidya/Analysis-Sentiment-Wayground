import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from scripts import viz_final_results as viz
from scripts import visualisasi_final_pca_tsne_svm_2d as viz_pca
from scripts.experiments import common


def test_holdout_visualization_uses_stage5_size_and_review_order(tmp_path, monkeypatch):
    holdout_path = tmp_path / "holdout.csv"
    predictions_path = tmp_path / "predictions.csv"
    monkeypatch.setattr(viz, "STAGE5_HOLDOUT", holdout_path)
    monkeypatch.setattr(viz, "HOLDOUT_PREDICTIONS_PATH", predictions_path)
    holdout = pd.DataFrame({
        "dataset_index": [12, 3], "reviewId": ["id-b", "id-a"],
        "sentiment_label_final": ["Positif", "Negatif"], "processed_text": ["bagus ajar", "gagal login"],
    })
    holdout.to_csv(holdout_path, sep=";", index=False)
    predictions = holdout.drop(columns="processed_text").rename(columns={"sentiment_label_final": "actual_sentiment"})
    predictions["actual_sentiment"] = predictions["actual_sentiment"].str.casefold()
    predictions["predicted_sentiment"] = ["positif", "netral"]
    predictions.to_csv(predictions_path, index=False)

    loaded = viz.load_holdout_predictions({"holdout_rows": 2})
    assert loaded["processed_text"].tolist() == holdout["processed_text"].tolist()
    with pytest.raises(ValueError, match="Jumlah holdout"):
        viz.load_holdout_predictions({"holdout_rows": 3})

    predictions.iloc[::-1].to_csv(predictions_path, index=False)
    with pytest.raises(ValueError, match="dataset_index"):
        viz.load_holdout_predictions({"holdout_rows": 2})


def test_tfidf_visualization_keeps_the_unigram_series():
    rows = [
        {"max_features": 2000, "ngram_range": [1, n], "sublinear_tf": True, "cv_f1_mean": 0.8}
        for n in (1, 2, 3)
    ]
    assert [row[1] for row in viz.load_tfidf_results({"results": rows})] == ["1-gram", "1-2 gram", "1-3 gram"]


def test_locked_experiment_uses_only_the_verified_artifact(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "PROJECT_ROOT", tmp_path)
    path = tmp_path / "experiment_6.json"
    identity = {"development_rows": 12}
    payload = {"input_identity": identity, "winner_by_cv_f1_macro": "ovo"}
    content = json.dumps(payload).encode("utf-8-sig")
    path.write_bytes(content)
    lock = {"experiment_verification": {"results": {
        "experiment_6": {"path": path.name, "sha256": hashlib.sha256(content).hexdigest()},
    }}}

    assert common.load_locked_experiment(lock, 6, identity) == (path, payload)
    with pytest.raises(ValueError, match="split berbeda"):
        common.load_locked_experiment(lock, 6, {"development_rows": 10})

    path.write_bytes(content.replace(b'"ovo"', b'"ovr"'))
    with pytest.raises(ValueError, match="Checksum Eksperimen 6"):
        common.load_locked_experiment(lock, 6, identity)


def test_svm_2d_draws_vertical_margin_lines_without_expanding_the_view():
    boundaries = dict(viz_pca.svm_boundaries_in_view([2, 0], 0, (-1, 1), (-2, 2)))
    assert set(boundaries) == {-1, 0, 1}
    for level, points in boundaries.items():
        np.testing.assert_allclose(points[:, 0], level / 2)
        np.testing.assert_allclose(points[:, 1], [-2, 2])

    collapsed = dict(viz_pca.svm_boundaries_in_view([1e-6, 0], 1, (-1, 1), (-2, 2)))
    assert set(collapsed) == {1}
