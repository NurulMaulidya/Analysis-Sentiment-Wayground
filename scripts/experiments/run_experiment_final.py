"""
RUN ALL FINAL EXPERIMENTS - WAYGROUND SENTIMENT ANALYSIS

Single entry point untuk menjalankan seluruh eksperimen final secara
berurutan dan menyimpan semua hasil eksperimen.

ALUR:
    Experiment 3 -> TF-IDF
          ↓
    Experiment 4 -> SVM
          ↓
    Experiment 5 -> Class Imbalance
          ↓
    Experiment 6 -> OvO vs OvR
          ↓
    Experiment 7 -> Regularization / Generalization Gap

PRINSIP:
- Holdout tidak digunakan untuk selection.
- Setiap experiment menghasilkan artifact JSON/CSV sendiri.
- Experiment berikutnya hanya boleh memakai artifact experiment sebelumnya.
- Script ini ORCHESTRATOR, bukan tempat memilih parameter final.
- shared/final_config.py adalah sumber konfigurasi final setelah selection.
- Script ini tidak melatih final model.
- Jika satu tahap gagal, proses berhenti agar hasil parsial tidak dianggap final.

JALANKAN:
    python scripts/experiments/run_experiment_final.py

OPSIONAL:
    python scripts/experiments/run_experiment_final.py --continue-on-error
    python scripts/experiments/run_experiment_final.py --from 3
    python scripts/experiments/run_experiment_final.py --only 5
    python scripts/experiments/run_experiment_final.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = PROJECT_ROOT / "scripts" / "experiments"
OUTPUT_DIR = PROJECT_ROOT / "output" / "experiments"
RUNS_DIR = OUTPUT_DIR / "runs"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.experiments.common import experiment_identity

# ---------------------------------------------------------------------------
# EXPERIMENT REGISTRY
# ---------------------------------------------------------------------------

EXPERIMENTS: dict[int, dict[str, Any]] = {
    3: {
        "name": "TF-IDF",
        "script_candidates": [
            "experiment_3_tfidf.py",
        ],
        "expected_outputs": [
            "experiment_3_tfidf_results.json",
            "experiment_3_tfidf_results.csv",
        ],
        "description": (
            "Menguji konfigurasi TF-IDF dan memilih kandidat berdasarkan "
            "CV Macro F1."
        ),
    },
    4: {
        "name": "SVM",
        "script_candidates": [
            "experiment_4_svm.py",
        ],
        "expected_outputs": [
            "experiment_4_svm_results.json",
            "experiment_4_svm_results.csv",
        ],
        "description": (
            "Menguji kernel dan hyperparameter SVM menggunakan konfigurasi "
            "TF-IDF dari Experiment 3."
        ),
    },
    5: {
        "name": "Class Imbalance",
        "script_candidates": [
            "experiment_5_class_imbalance.py",
        ],
        "expected_outputs": [
            "experiment_5_class_imbalance_results.json",
        ],
        "description": (
            "Membandingkan none, class_weight_balanced, random_over, "
            "random_under, dan SMOTE."
        ),
    },
    6: {
        "name": "Multiclass OvO vs OvR",
        "script_candidates": [
            "experiment_6_ovo_ovr.py",
            "experiment_6_ovo_ovr(3).py",
        ],
        "expected_outputs": [
            "experiment_6_ovo_ovr_results.json",
            "experiment_6_ovo_ovr_results.csv",
        ],
        "description": (
            "Membandingkan One-vs-One dan One-vs-Rest dengan konfigurasi "
            "Experiment 3-5 yang sudah dikunci."
        ),
    },
    7: {
        "name": "Regularization / Generalization Gap",
        "script_candidates": [
            "experiment_7_regularization.py",
            "experiment_7_regularization_gap_constrained.py",
        ],
        "expected_outputs": [
            "experiment_7_regularization_gap_constrained.json",
            "experiment_7_regularization_gap_constrained.csv",
        ],
        "description": (
            "Menguji stabilitas/generalization gap. Hasilnya bersifat "
            "diagnostic dan tidak boleh mengganti konfigurasi final secara "
            "otomatis."
        ),
    },
}


# ---------------------------------------------------------------------------
# UTILITIES
# ---------------------------------------------------------------------------

def print_banner(title: str) -> None:
    print()
    print("=" * 90)
    print(title)
    print("=" * 90)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat()


def find_script(exp_id: int) -> Path:
    info = EXPERIMENTS[exp_id]

    for filename in info["script_candidates"]:
        path = EXPERIMENT_DIR / filename
        if path.exists():
            return path

    candidates = ", ".join(info["script_candidates"])
    raise FileNotFoundError(
        f"Script Experiment {exp_id} ({info['name']}) tidak ditemukan.\n"
        f"Dicari di: {EXPERIMENT_DIR}\n"
        f"Kandidat: {candidates}"
    )


def validate_output_files(exp_id: int, artifact_dir: Path, identity: dict) -> list[Path]:
    files = [artifact_dir / name for name in EXPERIMENTS[exp_id]["expected_outputs"]]
    for path in files:
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Artifact Eksperimen {exp_id} tidak lengkap: {path}")
        if path.suffix == ".json" and read_json_summary(path).get("input_identity") != identity:
            raise RuntimeError(f"Identitas dataset atau split pada artifact tidak sesuai: {path}")
    return files


def copy_prerequisites(first: int, artifact_dir: Path, identity: dict) -> str | None:
    if first == 3:
        return None
    earlier = set(range(3, first))
    for previous in sorted(RUNS_DIR.iterdir(), reverse=True):
        if previous == artifact_dir.parent:
            continue
        manifest = read_json_summary(previous / "run_manifest.json")
        if manifest.get("input_identity") != identity:
            continue
        succeeded = {r["experiment"] for r in manifest.get("results", []) if r.get("status") == "success"}
        if not earlier.issubset(succeeded | set(manifest.get("inherited_experiments", []))):
            continue
        try:
            files = [path for exp_id in sorted(earlier)
                     for path in validate_output_files(exp_id, previous / "artifacts", identity)]
        except RuntimeError:
            continue
        for path in files:
            shutil.copy2(path, artifact_dir / path.name)
        return previous.name
    raise RuntimeError("Artifact pendahulu yang cocok belum tersedia. Jalankan mulai Eksperimen 3.")


def run_script(
    exp_id: int,
    script_path: Path,
    log_path: Path,
    artifact_dir: Path,
) -> tuple[int, float]:
    """
    Jalankan experiment menggunakan interpreter Python yang sama dengan
    orchestrator.
    """

    command = [
        sys.executable,
        "-X", "utf8", "-B", "-u",
        str(script_path),
    ]

    print(f"[RUN] {' '.join(command)}")
    print(f"[LOG] {log_path}")

    started = time.perf_counter()

    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            env={**os.environ, "WAYGROUND_EXPERIMENT_OUTPUT_DIR": str(artifact_dir)},
            bufsize=1,
        )

        assert process.stdout is not None

        for line in process.stdout:
            print(line, end="")
            log.write(line)
            log.flush()

        return_code = process.wait()

    elapsed = time.perf_counter() - started

    return return_code, elapsed


def read_json_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}

    try:
        with path.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            return {}

        return data
    except Exception:
        return {}


def extract_best_score(data: dict[str, Any]) -> float | None:
    candidates: list[Any] = []

    for key in (
        "cv_macro_f1_mean",
        "cv_f1_mean",
        "cv_macro_f1",
        "cv_mean_f1_macro",
        "mean_f1_macro",
        "score",
    ):
        if key in data:
            candidates.append(data[key])

    for parent_key in (
        "best",
        "selected",
        "winner",
        "locked_imbalance",
        "locked_multiclass",
        "best_configuration",
    ):
        parent = data.get(parent_key)

        if isinstance(parent, dict):
            for key in (
                "cv_macro_f1_mean",
                "cv_f1_mean",
                "cv_macro_f1",
                "cv_mean_f1_macro",
                "mean_f1_macro",
                "score",
            ):
                if key in parent:
                    candidates.append(parent[key])

    for value in candidates:
        try:
            return float(value)
        except (TypeError, ValueError):
            continue

    return None


def summarize_outputs(exp_id: int, outputs: list[Path]) -> dict[str, Any]:

    summary: dict[str, Any] = {
        "experiment": exp_id,
        "name": EXPERIMENTS[exp_id]["name"],
        "artifacts": [],
    }

    for path in outputs:
        item: dict[str, Any] = {
            "file": str(path.relative_to(PROJECT_ROOT)),
            "size_bytes": path.stat().st_size,
        }

        if path.suffix.lower() == ".json":
            data = read_json_summary(path)
            score = extract_best_score(data)

            if score is not None:
                item["cv_macro_f1"] = score

            for key in (
                "selection_status",
                "selected_method",
                "selected_strategy",
            ):
                if key in data:
                    item[key] = data[key]

            if isinstance(data.get("best"), dict):
                best = data["best"]

                for key in (
                    "C",
                    "kernel",
                    "method",
                    "strategy",
                    "max_features",
                    "ngram_range",
                ):
                    if key in best:
                        item[key] = best[key]

        summary["artifacts"].append(item)

    return summary


def write_run_manifest(
    run_dir: Path,
    manifest: dict[str, Any],
) -> Path:
    path = run_dir / "run_manifest.json"

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            manifest,
            f,
            indent=2,
            ensure_ascii=False,
        )

    return path


def write_experiment_summary(
    run_dir: Path,
    summaries: list[dict[str, Any]],
) -> Path:
    path = run_dir / "experiment_summary.json"

    payload = {
        "generated_at": now_iso(),
        "experiments": summaries,
    }

    with path.open("w", encoding="utf-8") as f:
        json.dump(
            payload,
            f,
            indent=2,
            ensure_ascii=False,
        )

    return path


def print_plan(exp_ids: list[int]) -> None:
    print_banner("FINAL EXPERIMENT RUNNER - PLAN")

    for exp_id in exp_ids:
        info = EXPERIMENTS[exp_id]
        print(
            f"[{exp_id}] Experiment {exp_id}: {info['name']}\n"
            f"    {info['description']}\n"
            f"    Script: {info['script_candidates'][0]}"
        )


# ---------------------------------------------------------------------------
# ARGUMENTS
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Menjalankan seluruh final experiment Wayground "
            "secara berurutan."
        )
    )

    parser.add_argument(
        "--from",
        dest="start",
        type=int,
        choices=[3, 4, 5, 6, 7],
        default=3,
        help="Mulai dari experiment tertentu. Default: 3",
    )

    parser.add_argument(
        "--only",
        dest="only",
        type=int,
        choices=[3, 4, 5, 6, 7],
        default=None,
        help="Jalankan hanya satu experiment.",
    )

    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help=(
            "Lanjut ke experiment berikutnya jika satu experiment gagal. "
            "Tidak disarankan untuk final run."
        ),
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Hanya tampilkan rencana tanpa menjalankan experiment.",
    )

    parser.add_argument(
        "--no-backup",
        action="store_true",
        help=argparse.SUPPRESS,
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# MAIN ORCHESTRATOR
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()

    if args.only is not None:
        experiment_ids = [args.only]
    else:
        experiment_ids = [
            exp_id
            for exp_id in [3, 4, 5, 6, 7]
            if exp_id >= args.start
        ]

    print_banner("WAYGROUND SENTIMENT ANALYSIS - FINAL EXPERIMENT RUNNER")

    print(f"Project root : {PROJECT_ROOT}")
    print(f"Python       : {sys.executable}")
    print(f"Python ver.  : {sys.version.split()[0]}")
    print(f"Output dir   : {OUTPUT_DIR}")
    print(f"Run dir      : {RUNS_DIR}")
    print(f"Started      : {now_iso()}")

    print_plan(experiment_ids)

    if args.dry_run:
        print("\n[DRY RUN] Tidak ada experiment yang dijalankan.")
        return 0

    # -----------------------------------------------------------------------
    # RUN DIRECTORY
    # -----------------------------------------------------------------------

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = RUNS_DIR / timestamp
    artifact_dir = run_dir / "artifacts"
    try:
        identity = experiment_identity()
        artifact_dir.mkdir(parents=True)
        inherited_from = copy_prerequisites(experiment_ids[0], artifact_dir, identity)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"[FAIL] Persiapan eksperimen: {exc}")
        return 1
    print(f"Data         : {identity['dataset_rows']} ulasan | development={identity['development_rows']} | holdout={identity['holdout_rows']}")
    print(f"Artifact run : {artifact_dir}")

    manifest: dict[str, Any] = {
        "run_id": timestamp,
        "started_at": now_iso(),
        "project_root": str(PROJECT_ROOT),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "experiment_order": experiment_ids,
        "input_identity": identity,
        "artifact_dir": str(artifact_dir),
        "inherited_from": inherited_from,
        "inherited_experiments": list(range(3, experiment_ids[0])) if inherited_from else [],
        "continue_on_error": bool(args.continue_on_error),
        "dry_run": False,
        "status": "running",
        "results": [],
    }

    summaries: list[dict[str, Any]] = []
    failed: list[int] = []

    # -----------------------------------------------------------------------
    # EXECUTE
    # -----------------------------------------------------------------------

    for exp_id in experiment_ids:
        info = EXPERIMENTS[exp_id]

        print_banner(
            f"EXPERIMENT {exp_id} - {info['name']}"
        )

        try:
            script_path = find_script(exp_id)

            print(f"[OK] Script ditemukan: {script_path}")

            log_path = (
                run_dir
                / f"experiment_{exp_id}_{timestamp}.log"
            )

            return_code, elapsed = run_script(
                exp_id=exp_id,
                script_path=script_path,
                log_path=log_path,
                artifact_dir=artifact_dir,
            )

            if return_code != 0:
                raise RuntimeError(
                    f"Experiment {exp_id} gagal dengan exit code "
                    f"{return_code}."
                )

            outputs = validate_output_files(exp_id, artifact_dir, identity)

            summary = summarize_outputs(exp_id, outputs)
            summary["status"] = "success"
            summary["elapsed_seconds"] = round(elapsed, 3)

            summaries.append(summary)

            manifest["results"].append(summary)

            print(
                f"\n[PASS] Experiment {exp_id} selesai "
                f"dalam {elapsed:.2f} detik."
            )

            print("[ARTIFACTS]")
            for path in outputs:
                print(
                    f"  - {path.relative_to(PROJECT_ROOT)}"
                )

        except Exception as exc:
            failed.append(exp_id)

            error = {
                "experiment": exp_id,
                "name": info["name"],
                "status": "failed",
                "error": str(exc),
                "time": now_iso(),
            }

            manifest["results"].append(error)

            print(
                f"\n[FAIL] Experiment {exp_id}: {exc}"
            )

            if not args.continue_on_error:
                manifest["status"] = "failed"
                manifest["finished_at"] = now_iso()

                write_run_manifest(
                    run_dir,
                    manifest,
                )

                write_experiment_summary(
                    run_dir,
                    summaries,
                )

                print(
                    "\n[STOP] Final experiment runner dihentikan."
                )
                print(
                    "Jangan gunakan hasil ini sebagai final "
                    "karena artifact chain belum lengkap."
                )

                return 1

    # -----------------------------------------------------------------------
    # FINAL SUMMARY
    # -----------------------------------------------------------------------

    manifest["finished_at"] = now_iso()

    if failed:
        manifest["status"] = "completed_with_errors"
    else:
        manifest["status"] = "success"

    manifest_path = write_run_manifest(
        run_dir,
        manifest,
    )

    summary_path = write_experiment_summary(
        run_dir,
        summaries,
    )

    print_banner("FINAL EXPERIMENT RUN SUMMARY")

    for item in summaries:
        exp_id = item["experiment"]
        name = item["name"]

        print(
            f"[{'PASS':<4}] Experiment {exp_id}: {name}"
        )

        for artifact in item.get("artifacts", []):
            score = artifact.get("cv_macro_f1")

            if score is not None:
                print(
                    f"       {artifact['file']} "
                    f"| CV Macro F1={score:.4f}"
                )
            else:
                print(
                    f"       {artifact['file']}"
                )

    if failed:
        print()
        print(
            "[WARN] Experiment gagal:",
            ", ".join(map(str, failed)),
        )

    print()
    print(f"Run manifest : {manifest_path}")
    print(f"Summary      : {summary_path}")
    print(f"Finished     : {manifest['finished_at']}")

    if not failed:
        print()
        print("=" * 90)
        print(f"EKSPERIMEN {', '.join(map(str, experiment_ids))} BERHASIL")
        print("=" * 90)
        print("Hasil CV kandidat tersimpan di folder artifact run.")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
