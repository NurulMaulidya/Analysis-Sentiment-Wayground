import json

import pytest

from scripts.lock_final_config import write_snapshot
from shared.final_config import get_final_config, matches_training_identity, model_configuration_sha256


def test_lock_snapshot_is_idempotent_and_archives_previous(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("lk")
    path = tmp_path / "best_config.json"
    path.write_bytes(b'{"old": true}')
    config = get_final_config()
    config["model_configuration_sha256"] = model_configuration_sha256()

    assert write_snapshot(config, path)
    first = path.read_bytes()
    assert not write_snapshot(config, path)
    assert path.read_bytes() == first
    assert next((tmp_path / "config-locks").glob("*/best_config.json")).read_bytes() == b'{"old": true}'

    config["labeling"]["neutral_threshold"] = 0.5
    with pytest.raises(ValueError, match=r"labeling\.neutral_threshold berbeda"):
        write_snapshot(config, path)
    assert path.read_bytes() == first


def test_previous_model_identity_requires_same_parameters_and_split():
    model = json.loads(json.dumps(get_final_config()["model"]))
    expected = {
        "dataset_sha256": "dataset",
        "development_sha256": "development",
        "holdout_sha256": "holdout",
        "config_sha256": model_configuration_sha256(),
    }
    report = {"identity": {**expected, "config_sha256": "old snapshot hash"}, "model": model}

    assert matches_training_identity(report, expected)
    assert not matches_training_identity(report, {**expected, "holdout_sha256": "other split"})
    model["svm"]["C"] *= 2
    assert not matches_training_identity(report, expected)
