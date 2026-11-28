"""Kunci konfigurasi model yang ditetapkan untuk dataset dan split aktif."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from hashlib import sha256 as hash_bytes
from pathlib import Path
from statistics import pstdev
from tempfile import NamedTemporaryFile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.labeling import LABELING_METHOD
from pipeline.run_pipeline import STAGE3, STAGE5_DEV, check_integrated_stage3, evaluate_locked_cv, read_auto, sha256
from scripts.experiments.common import load_canonical_dataset, experiment_identity
from scripts.experiments.run_experiment_final import RUNS_DIR, read_json_summary, validate_output_files
from shared.final_config import (
    BEST_CONFIG_PATH, get_final_config, model_configuration_sha256, validate_config, verify_best_config_agrees,
)


def candidate_evidence(identity: dict, run_dir: Path | None = None) -> dict | None:
    """Verifikasi bukti kandidat untuk dataset yang sama."""
    candidates = [run_dir.resolve()] if run_dir else sorted(RUNS_DIR.glob("*"), reverse=True)
    for directory in candidates:
        manifest_path = directory / "run_manifest.json"
        manifest = read_json_summary(manifest_path)
        completed = {r["experiment"] for r in manifest.get("results", []) if r.get("status") == "success"}
        completed.update(manifest.get("inherited_experiments", []))
        if (
            manifest.get("status") != "success"
            or manifest.get("input_identity") != identity
            or not {3, 4, 5, 6, 7}.issubset(completed)
        ):
            continue
        try:
            files = [validate_output_files(exp_id, directory / "artifacts", identity)[0] for exp_id in range(3, 8)]
        except RuntimeError:
            if run_dir:
                raise
            continue
        exp3, exp4, exp5, exp6, exp7 = map(read_json_summary, files)
        return {
            "run_manifest": str(manifest_path),
            "role": "candidate_cv_evidence",
            "holdout_used_for_selection": False,
            "results": {
                f"experiment_{number}": {"path": str(path), "sha256": sha256(path), "candidate": result}
                for number, path, result in zip(
                    range(3, 8), files,
                    (exp3["best"], exp4["best"], exp5["best"], exp6["locked_multiclass"], exp7["best"]),
                )
            },
            "experiment_7_role": "diagnostic_only",
        }
    if run_dir:
        raise ValueError(f"Run eksperimen belum lengkap atau berasal dari dataset/split berbeda: {run_dir}")
    return None


def build_snapshot(run_dir: Path | None) -> dict:
    validate_config(require_dataset=False)
    check_integrated_stage3(read_auto(STAGE3, keep_default_na=False))
    dataset, text_column, label_column = load_canonical_dataset()
    identity = experiment_identity()
    evidence = candidate_evidence(identity, run_dir)
    development = read_auto(STAGE5_DEV, keep_default_na=False)
    cv = evaluate_locked_cv(development)

    config = get_final_config()
    config.update(
        config_version="locked-active-dataset-v2",
        model_configuration_sha256=model_configuration_sha256(),
        source_of_truth={"file": "shared/final_config.py", "selection_performed_here": False},
        input_identity=identity,
        experiment_verification=evidence,
    )
    config["dataset"].update(
        rows=len(dataset), sha256=identity["dataset_sha256"],
        text_column=text_column, label_column=label_column,
        classes=sorted(dataset[label_column].unique()),
        class_distribution=dataset[label_column].value_counts().to_dict(),
        expert_validated_rows=int(dataset["label_source"].eq("Expert").sum()),
    )
    config["split"].update(train_rows=identity["development_rows"], holdout_rows=identity["holdout_rows"])
    config["labeling"].update(
        method=f"{LABELING_METHOD} + validasi pakar",
        base_method=LABELING_METHOD,
        preprocessing_version=dataset["preprocessing_version"].iloc[0],
        signature=identity["labeling_signature"],
    )
    config["model"]["multiclass"]["implementation"] = {
        "ovo": "OneVsOneClassifier", "ovr": "OneVsRestClassifier",
    }[config["model"]["multiclass"]["strategy"]]
    config["evaluation"].update(
        selection_rule="Parameter yang ditetapkan pada shared/final_config.py",
        final_holdout_size=identity["holdout_rows"],
        cv_macro_f1=cv["f1_macro"]["mean"], cv_std=pstdev(cv["f1_macro"]["folds"]),
        cv=cv,
    )
    return config


def write_snapshot(config: dict, path: Path) -> bool:
    """Simpan atomik; identitas snapshot berulang tetap stabil."""
    previously_locked = path.read_bytes() if path.exists() else None
    if previously_locked is not None:
        try:
            previous = json.loads(previously_locked.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            previous = {}
        if isinstance(previous, dict):
            previous.pop("locked_at", None)
        if json.dumps(previous, sort_keys=True) == json.dumps(config, sort_keys=True):
            verify_best_config_agrees(path)
            return False
        digest = hash_bytes(previously_locked).hexdigest()
        backup = path.parent / "config-locks" / digest[:12] / path.name
        if backup.exists() and backup.read_bytes() != previously_locked:
            backup = path.parent / "config-locks" / digest / path.name
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            backup.write_bytes(previously_locked)

    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = {**config, "locked_at": datetime.now().astimezone().isoformat()}
    payload = json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temp_path = Path(handle.name)
        handle.write(payload)
    try:
        verify_best_config_agrees(temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Folder run eksperimen kandidat. Default memakai run lengkap terbaru yang cocok.")
    args = parser.parse_args()

    try:
        config = build_snapshot(args.run_dir)
        changed = write_snapshot(config, BEST_CONFIG_PATH)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"[FAIL] Penguncian konfigurasi: {exc}")
        return 1

    split = config["split"]
    print(f"[DATA] {config['dataset']['rows']:,} ulasan | development={split['train_rows']:,} | holdout={split['holdout_rows']:,}")
    print(f"[LABELING] {config['labeling']['preprocessing_version']} | threshold={config['labeling']['neutral_threshold']}")
    print(f"[MODEL] {config['model']}")
    print(f"[CV] Macro F1 konfigurasi terkunci={config['evaluation']['cv_macro_f1']:.4f} pada development")
    if evidence := config["experiment_verification"]:
        print(f"[KANDIDAT] Manifest tervalidasi: {evidence['run_manifest']}")
    print(f"[PASS] {'Snapshot tersimpan' if changed else 'Snapshot sudah sesuai'}: {BEST_CONFIG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
