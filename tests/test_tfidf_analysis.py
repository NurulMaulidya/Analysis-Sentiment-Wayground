import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from pipeline import tfidf_analysis
from scripts.train_final_model import build_classifier, build_vectorizer


def test_tfidf_analysis_transforms_official_development_with_model_vocabulary(tmp_path, monkeypatch):
    data = pd.DataFrame({
        "processed_text": ["seru main", "error masuk", "fitur kelas", "belajar seru", "gagal masuk", "tugas kelas", "khusus holdout"],
        "sentiment_label_final": ["positif", "negatif", "netral", "positif", "negatif", "netral", "netral"],
        "preprocessing_version": "skripsi-v3",
    })
    ids = [5, 3, 1, 4, 0, 2]
    stage5_identity = {
        "dataset_sha256": "dataset", "development_sha256": "dev", "holdout_sha256": "holdout",
        "dataset_rows": 7, "holdout_rows": 1,
    }
    model_identity = {key: value for key, value in stage5_identity.items() if key.endswith("_sha256")}
    model_identity["config_sha256"] = tfidf_analysis.model_configuration_sha256()
    development = data.iloc[ids]
    model = Pipeline([("tfidf", build_vectorizer()), ("classifier", build_classifier())])
    model.fit(development["processed_text"], development["sentiment_label_final"])
    model.wayground_preprocessing_version_ = "skripsi-v3"
    model.wayground_training_identity_ = model_identity
    model.wayground_dataset_sha256_ = model_identity["dataset_sha256"]
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    expected = model.named_steps["tfidf"].transform(development["processed_text"]).toarray()

    def forbid_fit(*args, **kwargs):
        pytest.fail("Analisis harus memakai vectorizer hasil training.")

    def feature_importance(vectorizer, model, matrix, labels, *, top_n):
        assert "holdout" not in vectorizer.vocabulary_
        np.testing.assert_allclose(matrix.toarray(), expected)
        assert labels.tolist() == development["sentiment_label_final"].tolist()
        return pd.DataFrame(), pd.DataFrame(), "fixture"

    monkeypatch.setattr(TfidfVectorizer, "fit_transform", forbid_fit)
    monkeypatch.setattr(tfidf_analysis, "verify_best_config_agrees", lambda: {"input_identity": stage5_identity})
    monkeypatch.setattr(tfidf_analysis, "load_development_cohort",
                        lambda: (data, ids, stage5_identity, tfidf_analysis.PROJECT_ROOT / "fixture.csv"))
    monkeypatch.setattr(tfidf_analysis, "analyze_svm_feature_importance", feature_importance)

    result = tfidf_analysis.analyze(model_path=str(path), top_features=3, sample_docs=3)
    assert result["summary"]["dataset"]["development_rows"] == len(ids)
    assert result["summary"]["vectorizer"]["features"] == expected.shape[1]
    assert result["summary"]["vectorizer"]["holdout_used_for_tfidf"] is False

    with pytest.raises(ValueError, match="Identitas split"):
        tfidf_analysis.load_fitted_pipeline(path, {**model_identity, "development_sha256": "split lama"}, "skripsi-v3")
