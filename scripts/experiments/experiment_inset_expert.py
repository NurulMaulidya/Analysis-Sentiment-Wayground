"""Latih TF-IDF + SVM dari InSet asli dan bandingkan dengan label pakar."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
import sklearn
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score

from pipeline.integrate_expert_labels import DEFAULT_EXPERT, match_expert_labels, read_table
from pipeline.run_pipeline import sha256
from scripts.evaluate_oof_generalization import macro_metrics
from scripts.experiments.common import load_development_cohort, normalize_labels
from scripts.experiments.experiment_labeling_expansion import INSET_DIR, INSET_REPO, development_rows
from scripts.train_final_model import EXPECTED_CLASSES, build_final_pipeline
from shared import lexicon, preprocessing
from shared.constants import ACTIVE_DICTIONARY_PATHS, PREPROCESSING_VERSION
from shared.final_config import NEUTRAL_THRESHOLD
from shared.final_config import CV_FOLDS, FINAL_MODEL_CONFIG, OUTPUT_DIR, RANDOM_STATE, TEXT_COLUMN
from shared.lexicon import TwoLexicon, classify_sentiment
from shared.model_input import predict_processed
from shared.preprocessing import preprocess_text
from shared.review_split import cv_review_folds

RUNS_DIR = OUTPUT_DIR / "runs"
ORIGINAL_FILES = ((INSET_DIR / "inset_positive.tsv", 1), (INSET_DIR / "inset_negative.tsv", -1))
THRESHOLD = NEUTRAL_THRESHOLD
NO_PREDICTION = "tanpa_prediksi"
LABEL_COLUMNS = ["dataset_index", "reviewId", "content", TEXT_COLUMN, "label_inset", "skor_inset", "label_pakar",
                 "partisi_stage5", "peran_eksperimen"]


def read_original_inset(paths):
    """Standarkan kunci dengan preprocessing yang sama, tanpa bobot kamus aktif."""
    variants = defaultdict(set)
    raw_by_sign = defaultdict(set)
    stats = {}
    for path, sign in paths:
        counts = Counter()
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
            if reader.fieldnames != ["word", "weight"]:
                raise ValueError(f"Header InSet tidak sesuai pada {path.name}.")
            for row in reader:
                term = " ".join((row["word"] or "").casefold().split())
                try:
                    weight = int(row["weight"])
                except (ValueError, TypeError):
                    weight = 0
                if None in row or not term or not 1 <= weight * sign <= 5:
                    raise ValueError(f"Entri InSet tidak valid pada {path.name}:{reader.line_num}.")
                counts["baris_sumber"] += 1
                counts["duplikat_mentah"] += int(term in raw_by_sign[sign])
                raw_by_sign[sign].add(term)
                raw_text = term.replace("_", " ")
                normalized, steps = preprocess_text(raw_text, return_steps=True)
                if not normalized or len(steps["7_stemming_clauses"]) != 1:
                    counts["kosong_atau_lintas_klausa"] += 1
                elif len(raw_text.split()) > 1 and len(normalized.split()) == 1 and "_" not in normalized:
                    counts["frasa_hilang_konteks"] += 1
                else:
                    variants[normalized].add(weight)
        stats[path.name] = dict(counts)
    conflicts = {key: sorted(weights) for key, weights in variants.items() if min(weights) < 0 < max(weights)}
    weights = {key: min(values, key=abs) for key, values in variants.items() if key not in conflicts}
    return weights, {
        "sumber": stats, "konflik_mentah": sorted(raw_by_sign[1] & raw_by_sign[-1]),
        "konflik_normalisasi": conflicts,
        "kunci_dengan_bobot_sepolaritas_berbeda": sum(len(values) > 1 and key not in conflicts
                                                     for key, values in variants.items()),
        "positif_digunakan": sum(value > 0 for value in weights.values()),
        "negatif_digunakan": sum(value < 0 for value in weights.values()),
    }


def write_compiled_inset(directory, weights):
    paths = [directory / name for name in ("inset_positive_normalized.tsv", "inset_negative_normalized.tsv")]
    for path, sign in zip(paths, (1, -1)):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(("word", "weight"))
            writer.writerows((key, value) for key, value in sorted(weights.items()) if value * sign > 0)
    scorer = TwoLexicon(positive_path=paths[0], negative_path=paths[1])
    if scorer.get_combined_lexicons() != weights:
        raise ValueError("Hasil pembacaan lexicon tidak cocok dengan bobot InSet yang dikompilasi.")
    return scorer


def assign_roles(reviews, development_ids, expert, expert_labels):
    roles = pd.Series("holdout_tanpa_pakar", index=reviews.index)
    is_dev = reviews.index.isin(development_ids)
    protected = ~development_rows(reviews, expert, expert_labels)
    matched = expert_labels.ne("")
    roles.loc[is_dev & ~protected] = "latih_label_inset"
    roles.loc[is_dev & protected & ~matched] = "development_dikeluarkan_karena_pakar"
    roles.loc[is_dev & matched] = "pembanding_pakar_development"
    roles.loc[~is_dev & matched] = "uji_pakar_holdout"
    return roles


def label_reviews(reviews, scorer):
    clauses = reviews["processed_clauses"].map(json.loads)
    scores = []
    for index, text, groups in zip(reviews.index, reviews[TEXT_COLUMN], clauses):
        if " ".join(token for group in groups for token in group) != text:
            raise ValueError(f"processed_clauses berbeda dari processed_text pada ulasan {index}.")
        scores.append(classify_sentiment(text, threshold=THRESHOLD, clauses=groups, scorer=scorer))
    return pd.DataFrame(scores, index=reviews.index)


def compare_with_experts(labeled, model):
    if labeled.empty:
        raise ValueError("Partisi evaluasi tidak memiliki ulasan berlabel pakar.")
    result = labeled[["dataset_index", "reviewId", "label_pakar", "label_inset", "skor_inset"]].copy()
    predictions = predict_processed(model, labeled[TEXT_COLUMN].tolist())
    result["prediksi_svm"] = [label or NO_PREDICTION for label, _ in predictions]
    result["status_prediksi_svm"] = [status for _, status in predictions]
    columns = [*EXPECTED_CLASSES, NO_PREDICTION]
    metrics = {}
    for name, prediction in (("inset", "label_inset"), ("tfidf_svm", "prediksi_svm")):
        metrics[name] = macro_metrics(result["label_pakar"], result[prediction].to_numpy())
        matrix = confusion_matrix(result["label_pakar"], result[prediction], labels=columns)
        metrics[name]["confusion_matrix"] = matrix[:len(EXPECTED_CLASSES)].tolist()
    return result, {
        "ulasan": len(result), "dukungan_pakar": result["label_pakar"].value_counts().to_dict(),
        "matriks_baris": EXPECTED_CLASSES, "matriks_kolom": columns,
        "svm_tanpa_prediksi": int(result["prediksi_svm"].eq(NO_PREDICTION).sum()),
        "svm_tanpa_prediksi_dihitung_sebagai_kesalahan": True,
        **metrics,
    }


def publish_bundle(destination, populate):
    """Publikasikan hasil lengkap ketika seluruh file pada satu tahap selesai."""
    root = RUNS_DIR.resolve()
    if not destination.resolve().is_relative_to(root):
        raise ValueError("Direktori artefak di luar folder run eksperimen.")
    if destination.exists():
        return
    with TemporaryDirectory(prefix=".inset-expert-", dir=root) as temporary:
        bundle = Path(temporary) / "hasil"
        bundle.mkdir()
        populate(bundle)
        try:
            bundle.rename(destination)
        except FileExistsError:
            if not destination.is_dir():
                raise


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_comparison(directory, name, partition, model, identity, model_hash):
    predictions, metrics = compare_with_experts(partition, model)
    predictions_path = directory / f"{name}_prediksi.csv"
    predictions.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    write_json(directory / f"{name}_evaluasi.json", {
        "identity": identity, "model_sha256": model_hash, "prediksi_sha256": sha256(predictions_path), **metrics,
    })


def score_weak_validation(model, texts, labels):
    return f1_score(labels, model.predict(texts), labels=EXPECTED_CLASSES, average="macro", zero_division=0)


def develop(directory, data, development_ids, expert, identity):
    weights, normalization = read_original_inset(ORIGINAL_FILES)
    scorer = write_compiled_inset(directory, weights)
    score = label_reviews(data, scorer)
    # Match the original human annotation source using the experiment's own automatic labels.
    matched, audit, match_info = match_expert_labels(data.assign(sentiment_label_inset=score["label"]), expert)
    expert_labels = matched["sentiment_label_expert"]
    labeled = data.assign(
        dataset_index=data.index, label_inset=normalize_labels(score["label"]), skor_inset=score["raw_score"],
        label_pakar=normalize_labels(expert_labels).fillna(""),
        partisi_stage5="holdout", peran_eksperimen=assign_roles(data, development_ids, expert, expert_labels),
    )
    labeled.loc[development_ids, "partisi_stage5"] = "development"
    train = labeled.loc[labeled["peran_eksperimen"].eq("latih_label_inset")]
    labels = train["label_inset"]
    if labels.value_counts().reindex(EXPECTED_CLASSES, fill_value=0).min() < CV_FOLDS:
        raise ValueError("Development InSet memerlukan dukungan setiap kelas untuk cross-validation.")
    model = build_final_pipeline()
    cv = cv_review_folds(train, labels, n_splits=CV_FOLDS, seed=RANDOM_STATE)
    cv_scores = cross_val_score(model, train[TEXT_COLUMN], labels, cv=cv,
                                scoring=score_weak_validation, error_score="raise")
    model.fit(train[TEXT_COLUMN], labels)
    model.wayground_preprocessing_version_ = PREPROCESSING_VERSION
    model.wayground_dataset_sha256_ = identity["stage5"]["dataset_sha256"]
    model.wayground_inset_experiment_identity_ = identity
    model_file = directory / "inset_svm.joblib"
    joblib.dump(model, model_file)
    model_hash = sha256(model_file)
    labeled[LABEL_COLUMNS].to_csv(directory / "label_inset_dan_pakar.csv", index=False, encoding="utf-8-sig")
    audit.to_csv(directory / "audit_pencocokan_pakar.csv", index=False, encoding="utf-8-sig")
    expert_dev = labeled.loc[labeled["peran_eksperimen"].eq("pembanding_pakar_development")]
    write_comparison(directory, "development_pakar", expert_dev, model, identity, model_hash)
    write_json(directory / "run_manifest.json", {
        "identity": identity, "inset_source": INSET_REPO, "normalisasi_lexicon": normalization,
        "jumlah_per_peran": labeled["peran_eksperimen"].value_counts().to_dict(),
        "distribusi_label_inset": labeled["label_inset"].value_counts().to_dict(),
        "distribusi_latih_inset": labels.value_counts().to_dict(), "pencocokan_pakar": match_info,
        "cv_label_otomatis": {"macro_f1_mean": float(cv_scores.mean()), "fold_scores": cv_scores.tolist()},
        "label_pakar_dipakai_untuk_fit_atau_seleksi": False,
        "riwayat_pakar": "Development pernah digunakan untuk audit kamus Wayground. Holdout pernah digunakan dalam evaluasi historis model lama.",
        "artifact_sha256": {file.name: sha256(file) for file in directory.iterdir()},
    })


def show_evaluation(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    print(f"{path.stem} | {report['ulasan']} pakar | distribusi={report['dukungan_pakar']}")
    for name in ("inset", "tfidf_svm"):
        metrics = report[name]
        print(f"  {name}: Macro F1={metrics['f1_macro']:.4f} | F1 Netral={metrics['per_class']['netral']['f1-score']:.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-holdout", action="store_true", help="Evaluasi model tersimpan pada ulasan pakar holdout.")
    args = parser.parse_args(argv)
    data, development_ids, cohort, _ = load_development_cohort()
    expert, _ = read_table(DEFAULT_EXPERT)
    sources = [DEFAULT_EXPERT, *(path for path, _ in ORIGINAL_FILES), *ACTIVE_DICTIONARY_PATHS,
               Path(lexicon.__file__), Path(preprocessing.__file__), Path(__file__)]
    identity = {
        "stage5": cohort, "inputs_sha256": {path.name: sha256(path) for path in sources},
        "preprocessing_version": PREPROCESSING_VERSION, "threshold_netral": THRESHOLD, "tfidf_svm": FINAL_MODEL_CONFIG,
        "scikit_learn_version": sklearn.__version__,
    }
    identity = json.loads(json.dumps(identity, sort_keys=True, ensure_ascii=False))
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    run_dir = RUNS_DIR / f"inset-expert-{digest[:16]}"
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    publish_bundle(run_dir, lambda directory: develop(directory, data, development_ids, expert, identity))
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest["identity"] != identity or any(sha256(run_dir / name) != checksum
                                                 for name, checksum in manifest["artifact_sha256"].items()):
        raise ValueError(f"Identitas artefak eksperimen tidak sesuai pada {run_dir}.")
    lexicon_stats = manifest["normalisasi_lexicon"]
    print(f"INSET ASLI TERNORMALISASI | positif={lexicon_stats['positif_digunakan']:,} | "
          f"negatif={lexicon_stats['negatif_digunakan']:,} | ambang Netral={THRESHOLD:g}")
    print(f"Run: {run_dir}\nPeran: {manifest['jumlah_per_peran']}")
    print(f"Diagnostik CV pada label InSet: {manifest['cv_label_otomatis']['macro_f1_mean']:.4f}")
    show_evaluation(run_dir / "development_pakar_evaluasi.json")
    if args.evaluate_holdout:
        test_dir = run_dir / "uji_pakar_holdout"
        if not test_dir.exists():
            labeled = pd.read_csv(run_dir / "label_inset_dan_pakar.csv", encoding="utf-8-sig", keep_default_na=False)
            test = labeled.loc[labeled["peran_eksperimen"].eq("uji_pakar_holdout")]
            model = joblib.load(run_dir / "inset_svm.joblib")
            publish_bundle(test_dir, lambda directory: write_comparison(
                directory, "holdout_pakar", test, model, identity, manifest["artifact_sha256"]["inset_svm.joblib"],
            ))
        report_path = test_dir / "holdout_pakar_evaluasi.json"
        saved = json.loads(report_path.read_text(encoding="utf-8"))
        if (saved["identity"] != identity or saved["model_sha256"] != manifest["artifact_sha256"]["inset_svm.joblib"]
                or saved["prediksi_sha256"] != sha256(test_dir / "holdout_pakar_prediksi.csv")):
            raise ValueError("Identitas model, konfigurasi, atau prediksi holdout tidak sesuai.")
        show_evaluation(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
