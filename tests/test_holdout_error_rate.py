import json

import pytest

from scripts import train_final_model


def test_saved_confusion_matrix_adds_overall_and_class_error_rates(tmp_path, monkeypatch):
    path = tmp_path / "evaluation.json"
    monkeypatch.setattr(train_final_model, "FINAL_EVALUATION_PATH", path)
    evaluation = {
        "confusion_matrix_labels": ["negatif", "netral", "positif"],
        "confusion_matrix": [[2, 1, 0], [0, 0, 0], [1, 0, 6]],
        "holdout_metrics": {"accuracy": 0.8, "f1_macro": 0.7},
        "metrics": {"holdout_accuracy": 0.8},
        "per_class": {
            "negatif": {"support": 3}, "netral": {"support": 0}, "positif": {"support": 7},
        },
    }

    train_final_model.save_evaluation_with_error_rates(evaluation)
    saved = json.loads(path.read_text(encoding="utf-8"))

    assert saved["holdout_metrics"] == {"accuracy": 0.8, "f1_macro": 0.7, "error_rate": 0.2, "misclassified": 2}
    assert saved["metrics"]["holdout_error_rate"] == 0.2
    assert saved["per_class"]["negatif"] == {"support": 3, "error_rate": 1 / 3, "misclassified": 1}
    assert saved["per_class"]["netral"]["error_rate"] is None

    original = path.read_bytes()
    train_final_model.save_evaluation_with_error_rates(saved)
    assert path.read_bytes() == original

    saved["holdout_metrics"]["accuracy"] = 0.9
    with pytest.raises(ValueError, match="akurasi holdout tidak konsisten"):
        train_final_model.save_evaluation_with_error_rates(saved)
    assert path.read_bytes() == original
