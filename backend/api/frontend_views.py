"""Read-only presentation endpoints for the Wayground analysis workspace."""
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from flask import Blueprint, Response, abort, jsonify, request, send_file

from backend.database_models import AnalysisSession, AspectResult, ReviewData, db
from backend.services.prediction_service import load_final_pipeline
from backend.services.preprocessing_service import preprocess_full
from backend.services import research_dataset, research_experiments
from backend.services.upload_service import (
    MAX_UPLOAD_ROWS, POSSIBLE_LABEL_COLUMNS, allowed_file, find_content_column, read_uploaded_dataframe,
)
from scripts.experiments.common import load_locked_experiment
from shared.final_config import (
    FINAL_EVALUATION_PATH, FINAL_PREDICTIONS_PATH, PROJECT_ROOT,
    matches_training_identity, model_configuration_sha256, verify_best_config_agrees,
)
from shared.labels import CANONICAL_CLASSES, normalize_label

frontend_views = Blueprint("frontend_views", __name__, url_prefix="/api/v1")
EXPERIMENTS = FINAL_EVALUATION_PATH.parent
PIPELINE_OUTPUT = PROJECT_ROOT / "data/pipeline_output"
PROJECTIONS = PROJECT_ROOT / "output/visualization_test/final_explained"
PROJECTION_PLOTS = {
    "pca": "01_pca_2d_dengan_keterangan.png",
    "tsne": "03_tsne_2d_dengan_keterangan.png",
}
STAGE_KEYS = {
    "cleaning": "cleaned", "case_folding": "case_folded", "tokenizing": "tokenized",
    "normalization": "normalized", "negation": "negation", "stopwords": "stopwords",
    "stemming": "stemmed", "final": "final",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def feature_rows(texts, *, details=False):
    vectorizer = load_final_pipeline().named_steps["tfidf"]
    matrix = vectorizer.transform(texts)
    names = vectorizer.get_feature_names_out()
    for text, vec in zip(texts, matrix):
        result = {
            "nonzero": int(vec.nnz),
            "vocabulary_size": len(names),
            "status": "ready" if vec.nnz else "zero_vector" if text.strip() else "empty_processed",
            "configuration": {"max_features": vectorizer.max_features, "ngram_range": vectorizer.ngram_range},
        }
        if details:
            tokens = sorted(zip(vec.indices, vec.data), key=lambda x: -x[1])
            result["features"] = [
                {"feature": str(names[col]), "idf": float(vectorizer.idf_[col]), "weight": float(weight)}
                for col, weight in tokens
            ]
        yield result


def analysis_flow(analysis):
    rows = ReviewData.query.filter_by(analysis_id=analysis.id)
    valid = rows.count()
    retained = rows.filter_by(is_duplicate=False)
    kept = retained.count()
    preprocessed = retained.filter(ReviewData.final_processed_text.isnot(None)).count()
    predicted = retained.filter(ReviewData.predicted_label.isnot(None))
    distribution = dict.fromkeys(CANONICAL_CLASSES, 0)
    distribution.update(dict(db.session.query(ReviewData.predicted_label, db.func.count(ReviewData.id))
                             .filter(predicted.whereclause).group_by(ReviewData.predicted_label).all()))
    predicted_n = sum(distribution[k] for k in CANONICAL_CLASSES)
    actual_distribution = dict.fromkeys(CANONICAL_CLASSES, 0)
    actual_distribution.update(dict(db.session.query(ReviewData.actual_label, db.func.count(ReviewData.id))
                                    .filter(retained.whereclause, ReviewData.actual_label.in_(CANONICAL_CLASSES))
                                    .group_by(ReviewData.actual_label).all()))
    actual = sum(actual_distribution.values())
    evaluable = predicted.filter(ReviewData.actual_label.in_(CANONICAL_CLASSES)).count()
    empty_processed = retained.filter_by(final_processed_text="").count()
    prediction_run = analysis.status in {"predicted", "aspects_completed", "completed"}
    # Prediction assigns a label to every retained nonempty vector.
    zero_vectors = preprocessed - empty_processed - predicted_n if prediction_run else None
    covered = db.session.query(AspectResult.review_id).filter_by(analysis_id=analysis.id).distinct().count()
    return {
        "uploaded": analysis.original_count, "valid_source": valid, "empty_source": analysis.original_count - valid,
        "source_complete": valid == analysis.original_count,
        "duplicates": valid - kept, "after_dedup": kept, "preprocessed": preprocessed,
        "empty_processed": empty_processed,
        "predicted": predicted_n, "with_aspects": covered, "without_aspects": max(0, predicted_n - covered),
        "evaluable": evaluable, "predicted_without_label": predicted_n - evaluable,
        "valid_actual_labels": actual, "missing_actual_labels": kept - actual if analysis.has_actual_labels else None,
        "distribution": distribution, "actual_distribution": actual_distribution,
        "zero_vectors": zero_vectors if zero_vectors is None or zero_vectors >= 0 else None,
        "prediction_run": prediction_run, "tfidf_ready": preprocessed > 0,
    }


def session_view(analysis):
    flow = analysis_flow(analysis)
    return {
        **analysis.to_dict(), "flow": flow, "prediction_count": flow["predicted"],
        "distribution": flow["distribution"], "dedup_ready": analysis.status != "uploaded",
        "preprocessing_ready": flow["preprocessed"] > 0, "predictions_ready": flow["predicted"] > 0,
        "aspects_ready": analysis.status in {"aspects_completed", "completed"},
        "evaluation_ready": analysis.evaluation is not None,
        "evaluated_count": (analysis.evaluation.correct_count + analysis.evaluation.incorrect_count)
        if analysis.evaluation else 0,
    }


def page_slice(items):
    page = max(1, request.args.get("page", 1, type=int))
    limit = max(1, min(100, request.args.get("limit", 20, type=int)))
    return {"data": items[(page - 1) * limit : page * limit], "pagination": {
        "page": page, "limit": limit, "total": len(items), "total_pages": (len(items) + limit - 1) // limit,
    }}


@frontend_views.post("/analysis/inspect")
def inspect_upload():
    upload = request.files.get("file")
    if not upload or not allowed_file(upload.filename):
        return jsonify(error="Pilih file CSV, TSV, atau TXT."), 400
    try:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "inspection.csv"
            upload.save(path)
            frame = read_uploaded_dataframe(path)
    except (OSError, ValueError, UnicodeError):
        return jsonify(error="File gagal dibaca. Periksa delimiter dan encoding."), 400
    if frame.empty or len(frame) > MAX_UPLOAD_ROWS:
        return jsonify(error=f"File harus berisi 1 sampai {MAX_UPLOAD_ROWS} baris."), 400
    columns = list(frame.columns)
    candidates = [name for name in columns if name.strip().lower() in POSSIBLE_LABEL_COLUMNS]
    issues = {}
    for column in columns:
        valid_labels = [normalize_label(value) for value in frame[column]]
        issues[column] = {
            "empty": [i for i, value in enumerate(frame[column], 1) if not value.strip()],
            "invalid": [i for i, (raw, label) in enumerate(zip(frame[column], valid_labels), 1)
                        if raw.strip() and label not in CANONICAL_CLASSES],
        }
    return jsonify(columns=columns, total=len(frame), content_column=find_content_column(frame),
                   label_candidates=candidates, label_issues=issues,
                   preview=frame.head(5).fillna("").to_dict(orient="records"))


@frontend_views.route("/analysis/<int:sid>/tfidf", methods=["GET", "POST"])
def session_features(sid):
    analysis = db.get_or_404(AnalysisSession, sid)
    rows = ReviewData.query.filter_by(analysis_id=sid, is_duplicate=False).filter(
        ReviewData.final_processed_text.isnot(None)).order_by(ReviewData.id).all()
    items = [
        {"id": review.id, "original_content": review.original_content, "final_processed_text": review.final_processed_text,
         **features}
        for review, features in zip(rows, feature_rows([review.final_processed_text for review in rows]) if rows else ())
    ]
    flow = {**analysis_flow(analysis), "feature_ready": sum(row["status"] == "ready" for row in items),
            "zero_vectors": sum(row["status"] == "zero_vector" for row in items),
            "tfidf_model_version": read_json(FINAL_EVALUATION_PATH)["model_version"] if rows else None}
    return jsonify(**page_slice(items), flow=flow)


@frontend_views.get("/analysis/<int:sid>/features/<int:rid>")
def review_features(sid, rid):
    review = ReviewData.query.filter_by(analysis_id=sid, id=rid).first_or_404()
    tfidf = (next(feature_rows([review.final_processed_text], details=True))
             if review.final_processed_text is not None else None)
    return jsonify(review={**review.to_comparison_dict(), "actual_label": review.actual_label,
                           "predicted_label": review.predicted_label}, tfidf=tfidf)


@frontend_views.get("/analysis/<int:sid>/aspect-reviews")
def aspect_reviews(sid):
    analysis = db.get_or_404(AnalysisSession, sid)
    aspect = request.args.get("aspect", "")
    sentiment = request.args.get("sentiment", "")
    search = request.args.get("search", "").strip().casefold()
    details = defaultdict(list)
    for row in analysis.aspects:
        details[row.review_id].append(row.to_dict())
    items = []
    for review in sorted(analysis.reviews, key=lambda row: row.id):
        if review.is_duplicate or review.predicted_label is None or search not in review.original_content.casefold():
            continue
        found = details[review.id]
        matching = [item for item in found if (not aspect or item["aspect_name"] == aspect)
                    and (not sentiment or item["sentiment"] == sentiment)]
        if (aspect == "__none__" and found) or (aspect != "__none__" and (aspect or sentiment) and not matching):
            continue
        items.append({**review.to_dict(), "aspect_details": matching if aspect or sentiment else found})
    return jsonify(**page_slice(items), flow=analysis_flow(analysis))


@frontend_views.get("/analysis/<int:sid>/export/<kind>")
def export(sid, kind):
    analysis = db.get_or_404(AnalysisSession, sid)
    if kind == "aspects":
        rows = [row.to_dict() for row in analysis.aspects]
    elif kind == "evaluation":
        rows = [analysis.evaluation.to_dict()] if analysis.evaluation else []
    elif kind == "confusion-matrix":
        evaluation = analysis.evaluation.to_dict() if analysis.evaluation else {}
        rows = [{"aktual": label, **dict(zip(CANONICAL_CLASSES, scores))}
                for label, scores in zip(CANONICAL_CLASSES, evaluation.get("confusion_matrix", []))]
    elif kind in {"validation", "preprocessing", "predictions"}:
        rows = [row.to_dict() for row in analysis.reviews if kind != "predictions" or row.predicted_label is not None]
    elif kind == "tfidf":
        reviews = [row for row in analysis.reviews if not row.is_duplicate and row.final_processed_text is not None]
        rows = [{"review_id": review.id, **feature}
                for review, result in zip(reviews, feature_rows([row.final_processed_text for row in reviews], details=True) if reviews else ())
                for feature in result["features"]]
    else:
        abort(404)
    stream = io.StringIO()
    if rows:
        def safe_cell(value):
            if isinstance(value, (dict, list)):
                return json.dumps(value, ensure_ascii=False)
            if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                return "'" + value
            return value

        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({key: safe_cell(value) for key, value in row.items()} for row in rows)
    return Response("\ufeff" + stream.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="analisis-{sid}-{kind}.csv"'})


def research_artifacts():
    lock = verify_best_config_agrees()
    identity = lock["input_identity"]
    evaluation = read_json(FINAL_EVALUATION_PATH)
    model_identity = {key: identity[key] for key in ("dataset_sha256", "development_sha256", "holdout_sha256")}
    model_identity["config_sha256"] = model_configuration_sha256()
    if not matches_training_identity(evaluation, model_identity, "configuration"):
        abort(409, description="Evaluasi penelitian tidak cocok dengan konfigurasi aktif.")
    return lock, evaluation


@frontend_views.get("/research")
def research():
    lock, evaluation = research_artifacts()
    identity = lock["input_identity"]
    model = evaluation["configuration"]
    experiments = []
    for number, result, metric, title in (
        (1, read_json(EXPERIMENTS / "experiment_1_split_results.json"), "cv_f1_macro_mean", "Rasio latih internal"),
        (2, read_json(EXPERIMENTS / "experiment_2_threshold.json"), "expert_validation", "Ambang Netral"),
    ):
        if result["input_identity"] == identity:
            winner = result["selected_result"]
            value = winner[metric]
            results = f"{title} {winner['train_ratio']:.0%}" if number == 1 else f"{title} {winner['threshold']:g}"
            experiments.append({"number": number, "result": results,
                                "metric": value if number == 1 else value["f1_macro"],
                                "metric_label": "Macro F1 CV" if number == 1 else "Macro F1 pakar development"})
    descriptions = {
        3: f"{model['tfidf']['max_features']:,} fitur maksimum", 4: f"{model['svm']['kernel']}, C={model['svm']['C']:g}",
        5: model["imbalance"]["method"], 6: model["multiclass"]["strategy"].upper(), 7: "Diagnostik gap latih–validasi",
    }
    for number in range(3, 8):
        load_locked_experiment(lock, number, identity)
        winner = lock["experiment_verification"]["results"][f"experiment_{number}"]["candidate"]
        score = winner.get("cv_f1_mean", winner.get("cv_macro_f1_mean", winner.get("mean_f1_macro")))
        experiments.append({"number": number, "result": descriptions[number], "metric": score, "metric_label": "Macro F1 CV"})
    by_aspect = defaultdict(lambda: dict.fromkeys(CANONICAL_CLASSES, 0))
    for row in stage4_aspect_rows(lock):
        by_aspect[row["aspect"]][row["sentiment"]] += 1
    aspect_counts = {name: sum(counts.values()) for name, counts in by_aspect.items()}
    data = evaluation["dataset"]
    distribution = data["class_distribution"]
    manifest = read_json(PROJECT_ROOT / "data/scraping_manifest.json")
    stats = {
        "positive": distribution["positif"], "negative": distribution["negatif"], "neutral": distribution["netral"],
        "labeled_count": data["total_samples"], "train_samples": data["development_samples"],
        "test_samples": data["holdout_samples"], "raw_samples": manifest["counts"]["output"],
        "model_version": evaluation["model_version"], "aspect_counts": aspect_counts, "aspect_sentiment": by_aspect,
    }
    return jsonify(stats=stats, evaluation=evaluation, model_version=evaluation["model_version"],
                   configuration=model, experiments=experiments,
                   selection={"development_cv": {"f1_macro_mean": lock["evaluation"]["cv_macro_f1"]}})


@frontend_views.get("/research/dataset")
def research_dataset_overview():
    lock, _ = research_artifacts()
    try:
        return jsonify(research_dataset.overview(lock["input_identity"]))
    except (FileNotFoundError, ValueError) as exc:
        return jsonify(error=dataset_error(exc)), 409


@frontend_views.get("/research/model-experiments")
def research_model_experiments():
    lock, evaluation = research_artifacts()
    return jsonify(research_experiments.overview(lock, evaluation))


@frontend_views.get("/research/dataset/<stage>")
def research_dataset_stage(stage):
    if stage not in research_dataset.STAGES:
        return jsonify(error="Tahap dataset tidak ditemukan."), 404
    lock, _ = research_artifacts()
    try:
        rows, statuses = research_dataset.browse(
            stage, lock["input_identity"], request.args.get("search", "").strip().casefold(),
            request.args.get("sentiment", ""), request.args.get("status", ""),
        )
    except (FileNotFoundError, ValueError) as exc:
        return jsonify(error=dataset_error(exc)), 409
    return jsonify(**page_slice(rows), statuses=statuses)


def dataset_error(exc):
    if isinstance(exc, FileNotFoundError):
        return f"Artefak {Path(exc.filename).name} belum tersedia."
    return str(exc)


def holdout_rows(evaluation):
    split = PIPELINE_OUTPUT / "stage5_split/holdout.csv"
    if hashlib.sha256(split.read_bytes()).hexdigest() != evaluation["identity"]["holdout_sha256"]:
        abort(409, description="Split holdout berbeda dari evaluasi tersimpan.")
    with split.open(encoding="utf-8-sig", newline="") as stream:
        expected = {row["dataset_index"]: row for row in csv.DictReader(stream, delimiter=";")}
    with FINAL_PREDICTIONS_PATH.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    seen = {row["dataset_index"] for row in rows}
    if len(rows) != len(expected) or seen != expected.keys():
        abort(409, description="Anggota holdout berbeda dari prediksi tersimpan.")
    for row in rows:
        original = expected[row["dataset_index"]]
        if (row["reviewId"], row["content"], row["processed_text"], row["actual_sentiment"]) != (
            original["reviewId"], original["content"], original["processed_text"],
            normalize_label(original["sentiment_label_final"]),
        ) or row["predicted_sentiment"] not in CANONICAL_CLASSES:
            abort(409, description="Teks atau label holdout berbeda dari prediksi tersimpan.")
    pairs = Counter((row["actual_sentiment"], row["predicted_sentiment"]) for row in rows)
    labels = evaluation["confusion_matrix_labels"]
    if [[pairs[a, b] for b in labels] for a in labels] != evaluation["confusion_matrix"]:
        abort(409, description="Confusion matrix berbeda dari prediksi tersimpan.")
    return rows


def selected_classes():
    actual, predicted = request.args.get("actual"), request.args.get("predicted")
    if actual not in CANONICAL_CLASSES or predicted not in CANONICAL_CLASSES:
        abort(400, description="Pilih kelas aktual dan prediksi yang dikenali.")
    return actual, predicted


@frontend_views.get("/research/confusion-reviews")
def research_confusion_reviews():
    _, evaluation = research_artifacts()
    actual, predicted = selected_classes()
    rows = [
        {"id": int(row["dataset_index"]), "original_content": row["content"],
         "actual_label": actual, "predicted_label": predicted, "label_source": row["label_source"]}
        for row in holdout_rows(evaluation)
        if row["actual_sentiment"] == actual and row["predicted_sentiment"] == predicted
    ]
    return jsonify(**page_slice(rows))


@frontend_views.get("/analysis/<int:sid>/confusion-reviews")
def analysis_confusion_reviews(sid):
    analysis = db.get_or_404(AnalysisSession, sid)
    if analysis.evaluation is None:
        abort(409, description="Jalankan evaluasi sesi terlebih dahulu.")
    actual, predicted = selected_classes()
    rows = db.session.query(ReviewData.id, ReviewData.original_content).filter_by(
        analysis_id=sid, is_duplicate=False, actual_label=actual, predicted_label=predicted,
    ).order_by(ReviewData.id).all()
    labels = list(CANONICAL_CLASSES)
    matrix = analysis.evaluation.to_dict()["confusion_matrix"]
    if len(rows) != matrix[labels.index(actual)][labels.index(predicted)]:
        abort(409, description="Prediksi sesi berbeda dari evaluasi tersimpan. Jalankan evaluasi ulang.")
    return jsonify(**page_slice([
        {"id": row.id, "original_content": row.original_content, "actual_label": actual, "predicted_label": predicted}
        for row in rows
    ]))


def holdout_review_detail(row, evaluation):
    pipeline = load_final_pipeline()
    if getattr(pipeline, "wayground_training_identity_", None) != evaluation["identity"]:
        abort(409, description="Model aktif berbeda dari model yang digunakan pada evaluasi ini.")
    version = getattr(pipeline, "wayground_preprocessing_version_", None)
    clean = preprocess_full(row["content"], version=version)
    if clean["final"] != row["processed_text"]:
        return None
    review = {"original": row["content"], "actual_label": row["actual_sentiment"],
              "predicted_label": row["predicted_sentiment"], "label_source": row["label_source"],
              **{key: clean[value] for key, value in STAGE_KEYS.items()}}
    tfidf = {**next(feature_rows([clean["final"]], details=True)), "model_version": evaluation["model_version"]}
    return {"review": review, "tfidf": tfidf}


@frontend_views.get("/research/holdout/<int:index>/features")
def research_holdout_features(index):
    _, evaluation = research_artifacts()
    row = next((item for item in holdout_rows(evaluation) if int(item["dataset_index"]) == index), None)
    if row is None:
        abort(404)
    detail = holdout_review_detail(row, evaluation)
    if detail is None:
        abort(409, description="Teks preprocessing saat ini berbeda dari hasil tersimpan.")
    return jsonify(**detail)


@frontend_views.get("/research/examples")
def research_examples():
    _, evaluation = research_artifacts()
    examples = []
    seen = set()
    for row in holdout_rows(evaluation):
        label = row["actual_sentiment"]
        if label in seen:
            continue
        detail = holdout_review_detail(row, evaluation)
        if detail is None:
            continue
        examples.append({"id": row["dataset_index"], "original": row["content"], "reference": label,
                         "prediction": row["predicted_sentiment"], "steps": detail["review"], "tfidf": detail["tfidf"]})
        seen.add(label)
        if seen == set(CANONICAL_CLASSES):
            break
    return jsonify(model_version=evaluation["model_version"], examples=examples)


def stage4_aspect_rows(lock):
    path = PIPELINE_OUTPUT / "stage4_aspects.csv"
    manifest = read_json(path.with_suffix(".manifest.json"))
    data = path.read_bytes()
    if (manifest["dataset_sha256"] != lock["input_identity"]["dataset_sha256"]
            or manifest["aspects_sha256"] != hashlib.sha256(data).hexdigest()):
        abort(409, description="Data aspek berbeda dari artefak penelitian aktif.")
    for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig")), delimiter=";"):
        label = normalize_label(row["aspect_sentiment_label"])
        if label not in CANONICAL_CLASSES:
            abort(409, description="Artefak penelitian memuat label aspek yang tidak dikenal.")
        yield {"id": int(row["dataset_index"]), "aspect": row["aspect"], "sentiment": label,
               "original_content": row["content"], "aspect_text": row["aspect_text"]}


@frontend_views.get("/research/aspect-reviews")
def research_aspect_reviews():
    lock, _ = research_artifacts()
    aspect = request.args.get("aspect", "")
    sentiment = request.args.get("sentiment", "")
    search = request.args.get("search", "").strip().casefold()
    rows = []
    for row in stage4_aspect_rows(lock):
        if (aspect and aspect != row["aspect"]) or (sentiment and sentiment != row["sentiment"]):
            continue
        if search and search not in row["original_content"].casefold() and search not in row["aspect_text"].casefold():
            continue
        rows.append(row)
    return jsonify(**page_slice(rows))


def available_projections(lock):
    report_path = PROJECTIONS / "final_visualization_report.json"
    if not report_path.is_file():
        return {}
    report = read_json(report_path)
    if (report.get("input_identity") != lock["input_identity"]
            or report.get("model_configuration_sha256") != model_configuration_sha256()):
        return {}
    return {key: f"/api/v1/research/projections/{key}"
            for key, filename in PROJECTION_PLOTS.items() if (PROJECTIONS / filename).is_file()}


@frontend_views.get("/research/projections/<key>")
def research_projection(key):
    lock, _ = research_artifacts()
    if key not in available_projections(lock):
        abort(404)
    return send_file(PROJECTIONS / PROJECTION_PLOTS[key], mimetype="image/png")


@frontend_views.get("/research/diagnostics")
def research_diagnostics():
    lock, evaluation = research_artifacts()
    identity = lock["input_identity"]
    curve = read_json(EXPERIMENTS / "learning_curve_final.json")
    oof = read_json(EXPERIMENTS / "oof_generalization_final.json")
    oof_config = {**oof["configuration"],
                  "multiclass": {"strategy": oof["configuration"]["multiclass"]["strategy"]}}
    if (curve["input_identity"] != identity or oof["input_identity"] != identity
            or curve["configuration_source"]["model_configuration_sha256"] != model_configuration_sha256()
            or oof_config != evaluation["configuration"]):
        abort(409, description="Kurva belajar atau evaluasi OOF berbeda dari model aktif.")
    _, multiclass = load_locked_experiment(lock, 6, identity)
    return jsonify(
        model_version=evaluation["model_version"], cv_folds=identity["cv_folds"],
        cv_f1=oof["cv"]["macro_f1_mean"], gap=oof["cv"]["paired_train_validation_gap_mean"],
        coverage=oof["deployment"]["coverage"],
        curve=[{"fraction": row["train_fraction_of_fold"], "samples": row["train_samples"],
                "train": row["train_f1_macro"], "cv": row["cv_f1_mean"], "neutral": row["cv_f1_netral_mean"]}
               for row in curve["results"]],
        strategies=[{"strategy": row["strategy"], "cv_f1": row["mean_f1_macro"], "std": row["std_f1_macro"],
                     "neutral": row["oof_classification_report"]["netral"]["f1-score"]}
                    for row in multiclass["strategies"]],
        winner=multiclass["winner_by_cv_f1_macro"],
        projections=available_projections(lock),
    )
