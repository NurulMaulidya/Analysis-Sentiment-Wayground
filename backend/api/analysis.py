"""
Analysis API Blueprint
======================
All API endpoints for the sentiment analysis website.

This blueprint implements the "pengujian model" flow described in
metodologi_final.md Bab 15:

    upload -> preprocess -> predict -> evaluate -> aspect analysis

The model is NEVER retrained here. The deployed artifact
``models/final/final_pipeline.joblib`` is loaded and only ``predict()`` is
called. TF-IDF is only ever used through ``transform()`` inside the
pre-fitted pipeline.
"""
from flask import Blueprint, request, jsonify, send_file
from datetime import datetime
from pathlib import Path
import pandas as pd
import json
import os
import csv

from werkzeug.utils import secure_filename

from backend.database_models import (
    db, AnalysisSession, ReviewData, AspectResult, EvaluationResult
)
from backend.services.preprocessing_service import (
    preprocess_full, STAGE_ORDER, STAGE_DISPLAY_NAMES, STAGE_TO_FIELD
)
from backend.services.prediction_service import (
    predict_batch, predict_with_labels, load_final_pipeline
)
from backend.services.aspect_service import (
    detect_aspects_for_review, detect_aspects_batch,
    aggregate_aspect_distribution, get_aspect_summary
)
from backend.services.upload_service import (
    ALLOWED_UPLOAD_EXTENSIONS,
    MAX_UPLOAD_ROWS,
    POSSIBLE_CONTENT_COLUMNS,
    POSSIBLE_LABEL_COLUMNS,
    UploadValidationError,
    allowed_file,
    count_rows,
    find_content_column,
    find_label_column,
    read_uploaded_dataframe,
    validate_upload,
)
from shared.labels import (
    CANONICAL_CLASSES,
    normalize_label,
    normalize_label_or_raise,
    to_display,
)
from shared.model_input import predict_processed, prepare_model_text, preprocessing_version
from shared.final_config import FINAL_EVALUATION_PATH
from pipeline.labeling import label_review
from backend.api.frontend_views import feature_rows, session_view

analysis_bp = Blueprint('analysis', __name__, url_prefix='/api/v1')


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def save_uploaded_file(file):
    """Save uploaded file and return path."""
    from backend.config import UPLOAD_DIR

    if not allowed_file(file.filename):
        return None

    # secure_filename mencegah path traversal pada nama file.
    safe_name = secure_filename(file.filename) or "upload.csv"
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{safe_name}"
    filepath = UPLOAD_DIR / filename
    file.save(filepath)
    return filepath


# =============================================================================
# ANALYSIS MANAGEMENT
# =============================================================================

@analysis_bp.route('/analysis', methods=['GET'])
def get_analyses():
    """Get all analysis sessions."""
    analyses = AnalysisSession.query.order_by(AnalysisSession.created_at.desc()).all()
    return jsonify({
        'success': True,
        'analyses': [session_view(a) for a in analyses]
    })


@analysis_bp.route('/analysis/<int:analysis_id>', methods=['GET'])
def get_analysis(analysis_id):
    """Get single analysis session."""
    analysis = AnalysisSession.query.get_or_404(analysis_id)

    # Get counts
    total_reviews = ReviewData.query.filter_by(analysis_id=analysis_id).count()
    duplicates = ReviewData.query.filter_by(analysis_id=analysis_id, is_duplicate=True).count()
    predicted = ReviewData.query.filter(
        ReviewData.analysis_id == analysis_id,
        ReviewData.predicted_label.isnot(None)
    ).count()

    result = session_view(analysis)
    result['total_reviews'] = total_reviews
    result['duplicates'] = duplicates
    result['predicted'] = predicted

    return jsonify({
        'success': True,
        'analysis': result
    })


@analysis_bp.route('/analysis/<int:analysis_id>', methods=['DELETE'])
def delete_analysis(analysis_id):
    """Delete analysis session and all related data."""
    analysis = AnalysisSession.query.get_or_404(analysis_id)

    # Delete file if exists
    if analysis.filepath and os.path.exists(analysis.filepath):
        try:
            os.remove(analysis.filepath)
        except:
            pass

    db.session.delete(analysis)
    db.session.commit()

    return jsonify({
        'success': True,
        'message': f'Analysis {analysis_id} deleted'
    })


# =============================================================================
# FILE UPLOAD
# =============================================================================

@analysis_bp.route('/analysis/upload', methods=['POST'])
def upload_analysis():
    """
    Upload a test file and create a new analysis session.

    Validation performed here (metodologi_final.md Bab 15 & 19):
      * extension must be .csv / .tsv / .txt
      * file must be parseable and non-empty
      * a review/content column must exist
      * row count limit
      * actual labels, when present, must map to a known class
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if not file.filename:
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({
            'error': (
                'Format file tidak didukung. Gunakan file .csv atau .tsv '
                'yang berisi kolom ulasan.'
            )
        }), 400

    filepath = save_uploaded_file(file)
    if filepath is None:
        return jsonify({'error': 'Failed to save file'}), 500

    try:
        try:
            df = read_uploaded_dataframe(filepath)
        except Exception as exc:
            return jsonify({
                'error': f'File tidak dapat dibaca: {exc}. '
                         'Pastikan file CSV/TSV yang valid dan tidak rusak.'
            }), 400

        # Validasi struktur file: kolom ulasan wajib, label opsional tetapi
        # nilai yang tidak dikenal harus ditolak.
        try:
            content_col, label_col, has_labels = validate_upload(
                df, content_column=request.form.get('content_column'), label_column=request.form.get('label_column'),
            )
        except UploadValidationError as exc:
            payload = {'error': exc.message}
            payload.update(exc.extra)
            return jsonify(payload), 400

        # Create analysis session
        analysis = AnalysisSession(
            name=request.form.get('name', f'Analysis {datetime.now().strftime("%Y-%m-%d %H:%M")}'),
            filename=file.filename,
            filepath=str(filepath),
            original_count=len(df),
            has_actual_labels=has_labels,
            label_column=label_col,
            status='uploaded'
        )
        db.session.add(analysis)
        db.session.flush()

        # Save reviews
        counts = count_rows(df, content_col, label_col)
        saved = 0
        skipped_empty = 0
        skipped_no_label = 0
        for _, row in df.iterrows():
            content = str(row[content_col]) if pd.notna(row.get(content_col)) else ''
            if not content.strip():
                skipped_empty += 1
                continue

            actual_label = None
            if has_labels:
                value = normalize_label(row.get(label_col))
                if value is None:
                    skipped_no_label += 1
                else:
                    actual_label = value

            review = ReviewData(
                analysis_id=analysis.id,
                original_content=content,
                actual_label=actual_label
            )
            db.session.add(review)
            saved += 1

        db.session.commit()

        return jsonify({
            'success': True,
            'analysis': analysis.to_dict(),
            'columns_detected': list(df.columns),
            'content_column': content_col,
            'label_column': label_col,
            'has_actual_labels': has_labels,
            'rows_uploaded': len(df),
            'rows_saved': saved,
            'rows_skipped_empty': skipped_empty,
            'rows_skipped_without_label': skipped_no_label,
        })

    except Exception as e:
        db.session.rollback()
        # Clean up file
        if filepath and os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({'error': str(e)}), 500


# =============================================================================
# PIPELINE OPERATIONS
# =============================================================================

@analysis_bp.route('/analysis/<int:analysis_id>/deduplicate', methods=['POST'])
def deduplicate_analysis(analysis_id):
    """Remove duplicate reviews based on content."""
    analysis = AnalysisSession.query.get_or_404(analysis_id)

    reviews = ReviewData.query.filter_by(analysis_id=analysis_id).all()

    seen_content = {}
    duplicates_count = 0

    for review in reviews:
        normalized = review.original_content.strip().lower()
        if not normalized:
            review.is_duplicate = True
            duplicates_count += 1
            continue

        if normalized in seen_content:
            review.is_duplicate = True
            review.duplicate_of = seen_content[normalized]
            duplicates_count += 1
        else:
            seen_content[normalized] = review.id
            review.is_duplicate = False
            review.duplicate_of = None

    after_dedup = len(reviews) - duplicates_count

    analysis.dedup_count = duplicates_count
    analysis.after_dedup_count = after_dedup
    analysis.status = 'deduplicated'

    db.session.commit()

    return jsonify({
        'success': True,
        'analysis_id': analysis_id,
        'total_reviews': len(reviews),
        'duplicates_found': duplicates_count,
        'after_dedup': after_dedup
    })


@analysis_bp.route('/analysis/<int:analysis_id>/preprocess', methods=['POST'])
def preprocess_analysis(analysis_id):
    """Run 7-step preprocessing on all reviews."""
    analysis = AnalysisSession.query.get_or_404(analysis_id)

    reviews = ReviewData.query.filter_by(
        analysis_id=analysis_id,
        is_duplicate=False
    ).all()

    processed = 0
    version = preprocessing_version(load_final_pipeline())
    for review in reviews:
        result = preprocess_full(review.original_content, version=version)

        review.cleaned_text = result['cleaned']
        review.case_folded_text = result['case_folded']
        review.tokenized_tokens = json.dumps(result['tokenized'])
        review.normalized_tokens = json.dumps(result['normalized'])
        review.negation_tokens = json.dumps(result['negation'])
        review.stopwords_tokens = json.dumps(result['stopwords'])
        review.stemmed_tokens = json.dumps(result['stemmed'])
        review.final_processed_text = result['final']

        processed += 1

    analysis.status = 'preprocessed'
    db.session.commit()

    return jsonify({
        'success': True,
        'analysis_id': analysis_id,
        'processed': processed
    })


@analysis_bp.route('/analysis/<int:analysis_id>/aspects', methods=['POST'])
def analyze_aspects(analysis_id):
    """Detect aspects for all reviews."""
    analysis = AnalysisSession.query.get_or_404(analysis_id)

    # Delete old aspect results
    AspectResult.query.filter_by(analysis_id=analysis_id).delete()

    reviews = ReviewData.query.filter(
        ReviewData.analysis_id == analysis_id,
        ReviewData.is_duplicate == False,
        ReviewData.predicted_label.isnot(None)
    ).all()

    detected_count = 0
    for review in reviews:
        result = detect_aspects_for_review(
            review.original_content,
            review.predicted_label
        )

        # Store detected aspects in review
        review.detected_aspects = json.dumps(result['detected_aspects'])

        # Store aspect results
        for aspect, details in result['aspect_details'].items():
            aspect_result = AspectResult(
                analysis_id=analysis_id,
                review_id=review.id,
                aspect_name=aspect,
                sentences=json.dumps(details['sentences']),
                sentiment=review.predicted_label
            )
            db.session.add(aspect_result)

        if result['has_aspects']:
            detected_count += 1

    analysis.status = 'aspects_completed'
    db.session.commit()

    return jsonify({
        'success': True,
        'analysis_id': analysis_id,
        'reviews_with_aspects': detected_count
    })


@analysis_bp.route('/analysis/<int:analysis_id>/predict', methods=['POST'])
def predict_analysis(analysis_id):
    """Run prediction on all preprocessed reviews."""
    analysis = AnalysisSession.query.get_or_404(analysis_id)

    reviews = ReviewData.query.filter(
        ReviewData.analysis_id == analysis_id,
        ReviewData.is_duplicate == False,
        ReviewData.final_processed_text.isnot(None)
    ).all()

    # Load pipeline once
    pipeline = load_final_pipeline()

    predicted = 0
    skipped = {}
    processed_texts = [prepare_model_text(pipeline, review.original_content) for review in reviews]
    for review, text, (pred, status) in zip(reviews, processed_texts, predict_processed(pipeline, processed_texts)):
        review.final_processed_text = text
        label = normalize_label(pred)

        review.predicted_label = label
        if label is None:
            review.is_correct = None
            skipped[status] = skipped.get(status, 0) + 1
            continue
        actual = normalize_label(review.actual_label)
        if actual is not None:
            review.is_correct = (label == actual)

        predicted += 1

    analysis.status = 'predicted'
    db.session.commit()

    # Get distribution
    distribution = {
        'positif': 0,
        'netral': 0,
        'negatif': 0
    }
    for label, count in db.session.query(
        ReviewData.predicted_label,
        db.func.count(ReviewData.id)
    ).filter(
        ReviewData.analysis_id == analysis_id,
        ReviewData.predicted_label.isnot(None)
    ).group_by(ReviewData.predicted_label).all():
        if label in distribution:
            distribution[label] = count

    return jsonify({
        'success': True,
        'analysis_id': analysis_id,
        'predicted': predicted,
        'skipped': skipped,
        'distribution': distribution
    })


@analysis_bp.route('/analysis/<int:analysis_id>/evaluate', methods=['POST'])
def evaluate_analysis(analysis_id):
    """Evaluate predictions against actual labels."""
    analysis = AnalysisSession.query.get_or_404(analysis_id)

    if not analysis.has_actual_labels:
        return jsonify({
            'success': False,
            'error': 'No actual labels available for evaluation'
        }), 400

    # Delete old evaluation
    EvaluationResult.query.filter_by(analysis_id=analysis_id).delete()

    reviews = ReviewData.query.filter(
        ReviewData.analysis_id == analysis_id,
        ReviewData.is_duplicate == False,
        ReviewData.actual_label.isnot(None),
        ReviewData.predicted_label.isnot(None)
    ).all()

    if not reviews:
        return jsonify({
            'success': False,
            'error': 'No reviews with both actual and predicted labels'
        }), 400

    # Get predictions. Only rows that have BOTH an actual and a predicted
    # label take part in the evaluation.
    from sklearn.metrics import (
        accuracy_score, classification_report, confusion_matrix,
        f1_score, precision_score, recall_score
    )

    actual = [normalize_label(r.actual_label) for r in reviews]
    predicted = [normalize_label(r.predicted_label) for r in reviews]

    labels = list(CANONICAL_CLASSES)

    metrics = {
        'accuracy': float(accuracy_score(actual, predicted)),
        'precision_macro': float(precision_score(actual, predicted, labels=labels, average='macro', zero_division=0)),
        'recall_macro': float(recall_score(actual, predicted, labels=labels, average='macro', zero_division=0)),
        'f1_macro': float(f1_score(actual, predicted, labels=labels, average='macro', zero_division=0)),
        'f1_weighted': float(f1_score(actual, predicted, labels=labels, average='weighted', zero_division=0))
    }

    cm = confusion_matrix(actual, predicted, labels=labels).tolist()
    report = classification_report(actual, predicted, labels=labels, zero_division=0, output_dict=True)

    actual_vs_predicted = [
        {'actual': a, 'predicted': p, 'correct': a == p}
        for a, p in zip(actual, predicted)
    ]

    correct = sum(1 for avp in actual_vs_predicted if avp['correct'])
    incorrect = len(actual_vs_predicted) - correct

    # Save evaluation
    evaluation = EvaluationResult(
        analysis_id=analysis_id,
        metrics=json.dumps(metrics),
        classification_report=json.dumps(report),
        confusion_matrix=json.dumps(cm),
        actual_vs_predicted=json.dumps(actual_vs_predicted),
        correct_count=correct,
        incorrect_count=incorrect
    )
    db.session.add(evaluation)

    analysis.status = 'completed'
    db.session.commit()

    return jsonify({
        'success': True,
        'analysis_id': analysis_id,
        'metrics': metrics,
        'correct_count': correct,
        'incorrect_count': incorrect,
        'total': len(reviews)
    })


# =============================================================================
# DATA RETRIEVAL
# =============================================================================

@analysis_bp.route('/analysis/<int:analysis_id>/original', methods=['GET'])
def get_original_data(analysis_id):
    """Get original dataset with pagination."""
    page = request.args.get('page', 1, type=int)
    limit = request.args.get('limit', 50, type=int)
    search = request.args.get('search', '')

    query = ReviewData.query.filter_by(analysis_id=analysis_id)

    status = request.args.get('status')
    if status in {'valid', 'duplicate'}:
        query = query.filter_by(is_duplicate=status == 'duplicate')

    if search:
        query = query.filter(ReviewData.original_content.ilike(f'%{search}%'))

    total = query.count()
    reviews = query.order_by(ReviewData.id).offset((page - 1) * limit).limit(limit).all()

    return jsonify({
        'success': True,
        'data': [r.to_dict() for r in reviews],
        'pagination': {
            'page': page,
            'limit': limit,
            'total': total,
            'total_pages': (total + limit - 1) // limit if limit else 0
        }
    })


@analysis_bp.route('/analysis/<int:analysis_id>/deduplicated', methods=['GET'])
def get_deduplicated_data(analysis_id):
    """Get deduplicated dataset."""
    page = request.args.get('page', 1, type=int)
    limit = request.args.get('limit', 50, type=int)
    show_duplicates = request.args.get('show_duplicates', 'false').lower() == 'true'

    query = ReviewData.query.filter_by(analysis_id=analysis_id)

    if not show_duplicates:
        query = query.filter_by(is_duplicate=False)

    total = query.count()
    reviews = query.order_by(ReviewData.id).offset((page - 1) * limit).limit(limit).all()

    # Stats
    total_reviews = ReviewData.query.filter_by(analysis_id=analysis_id).count()
    duplicates = ReviewData.query.filter_by(analysis_id=analysis_id, is_duplicate=True).count()

    return jsonify({
        'success': True,
        'data': [r.to_dict() for r in reviews],
        'stats': {
            'total': total_reviews,
            'duplicates': duplicates,
            'after_dedup': total_reviews - duplicates
        },
        'pagination': {
            'page': page,
            'limit': limit,
            'total': total,
            'total_pages': (total + limit - 1) // limit if limit else 0
        }
    })


@analysis_bp.route('/analysis/<int:analysis_id>/preprocessing/<stage>', methods=['GET'])
def get_preprocessing_stage(analysis_id, stage):
    """Get data at specific preprocessing stage."""
    if stage not in STAGE_TO_FIELD and stage != 'all':
        return jsonify({'error': f'Invalid stage: {stage}'}), 400

    page = request.args.get('page', 1, type=int)
    limit = request.args.get('limit', 50, type=int)
    search = request.args.get('search', '')

    query = ReviewData.query.filter(
        ReviewData.analysis_id == analysis_id,
        ReviewData.is_duplicate == False
    )

    if search:
        query = query.filter(ReviewData.original_content.ilike(f'%{search}%'))

    total = query.count()
    reviews = query.order_by(ReviewData.id).offset((page - 1) * limit).limit(limit).all()

    # Format data based on stage
    data = []
    field_map = {
        'original': 'original_content',
        'cleaning': 'cleaned_text',
        'case_folding': 'case_folded_text',
        'tokenizing': 'tokenized_tokens',
        'normalization': 'normalized_tokens',
        'negation': 'negation_tokens',
        'stopwords': 'stopwords_tokens',
        'stemming': 'stemmed_tokens',
        'final': 'final_processed_text'
    }

    for r in reviews:
        item = {
            'id': r.id,
            'original_content': r.original_content
        }

        if stage == 'all':
            for s, field in field_map.items():
                if 'tokens' in field:
                    val = getattr(r, field)
                    item[s] = json.loads(val) if val else []
                else:
                    item[s] = getattr(r, field, '')
        else:
            field = field_map.get(stage)
            if field:
                if 'tokens' in field:
                    val = getattr(r, field)
                    item[stage] = json.loads(val) if val else []
                else:
                    item[stage] = getattr(r, field, '')

        data.append(item)

    return jsonify({
        'success': True,
        'stage': stage,
        'data': data,
        'pagination': {
            'page': page,
            'limit': limit,
            'total': total,
            'total_pages': (total + limit - 1) // limit if limit else 0
        }
    })


@analysis_bp.route('/analysis/<int:analysis_id>/compare/<int:review_id>', methods=['GET'])
def get_review_comparison(analysis_id, review_id):
    """Get all preprocessing stages for a single review."""
    review = ReviewData.query.filter_by(
        id=review_id,
        analysis_id=analysis_id
    ).first_or_404()

    return jsonify({
        'success': True,
        'data': review.to_comparison_dict()
    })


@analysis_bp.route('/analysis/<int:analysis_id>/aspects', methods=['GET'])
def get_aspects_data(analysis_id):
    """Get aspect analysis results."""
    page = request.args.get('page', 1, type=int)
    limit = request.args.get('limit', 50, type=int)
    aspect_filter = request.args.get('aspect')

    # Get aspect results
    query = AspectResult.query.filter_by(analysis_id=analysis_id)

    if aspect_filter:
        query = query.filter_by(aspect_name=aspect_filter)

    total = query.count()
    aspects = query.order_by(AspectResult.id).offset((page - 1) * limit).limit(limit).all()

    # Get distribution
    distribution = aggregate_aspect_distribution([
        {'detected_aspects': [a.aspect_name], 'sentiment_label': a.sentiment}
        for a in AspectResult.query.filter_by(analysis_id=analysis_id).all()
    ])

    # Jumlah ulasan unik yang memiliki minimal satu aspek. Karena satu
    # ulasan dapat masuk ke beberapa aspek, nilai ini bisa lebih kecil
    # daripada total kemunculan aspek.
    reviews_with_aspects = (
        db.session.query(AspectResult.review_id)
        .filter_by(analysis_id=analysis_id)
        .distinct()
        .count()
    )

    summary = get_aspect_summary(distribution, reviews_with_aspects=reviews_with_aspects)
    analysis = db.get_or_404(AnalysisSession, analysis_id)

    return jsonify({
        'success': True,
        'data': [a.to_dict() for a in aspects],
        'distribution': distribution,
        'summary': summary,
        'ready': analysis.status in {'aspects_completed', 'completed'},
        'pagination': {
            'page': page,
            'limit': limit,
            'total': total,
            'total_pages': (total + limit - 1) // limit if limit else 0
        }
    })


@analysis_bp.route('/analysis/<int:analysis_id>/predictions', methods=['GET'])
def get_predictions_data(analysis_id):
    """Get prediction results."""
    page = request.args.get('page', 1, type=int)
    limit = request.args.get('limit', 50, type=int)
    sentiment = request.args.get('sentiment')
    search = request.args.get('search', '')

    query = ReviewData.query.filter(
        ReviewData.analysis_id == analysis_id,
        ReviewData.is_duplicate == False,
        ReviewData.predicted_label.isnot(None)
    )

    if sentiment:
        query = query.filter(ReviewData.predicted_label == sentiment.lower())

    if search:
        query = query.filter(
            db.or_(
                ReviewData.original_content.ilike(f'%{search}%'),
                ReviewData.final_processed_text.ilike(f'%{search}%')
            )
        )

    total = query.count()
    reviews = query.order_by(ReviewData.id).offset((page - 1) * limit).limit(limit).all()

    # Distribution
    distribution = {'positif': 0, 'netral': 0, 'negatif': 0}
    for label, count in db.session.query(
        ReviewData.predicted_label,
        db.func.count(ReviewData.id)
    ).filter(
        ReviewData.analysis_id == analysis_id,
        ReviewData.is_duplicate == False,
        ReviewData.predicted_label.isnot(None)
    ).group_by(ReviewData.predicted_label).all():
        if label in distribution:
            distribution[label] = count

    data = []
    for r in reviews:
        item = {
            'id': r.id,
            'original_content': r.original_content,
            'final_processed_text': r.final_processed_text,
            'predicted_label': r.predicted_label,
            'lexicon_label': normalize_label(label_review(r.original_content)[0]),
            'actual_label': r.actual_label,
            'is_correct': r.is_correct,
            'detected_aspects': json.loads(r.detected_aspects) if r.detected_aspects else []
        }
        data.append(item)

    return jsonify({
        'success': True,
        'data': data,
        'distribution': distribution,
        'pagination': {
            'page': page,
            'limit': limit,
            'total': total,
            'total_pages': (total + limit - 1) // limit if limit else 0
        }
    })


@analysis_bp.route('/analysis/<int:analysis_id>/evaluation', methods=['GET'])
def get_evaluation_data(analysis_id):
    """Get evaluation results."""
    evaluation = EvaluationResult.query.filter_by(analysis_id=analysis_id).first()

    if not evaluation:
        return jsonify({
            'success': True,
            'has_labels': False,
            'evaluation': None
        })

    return jsonify({
        'success': True,
        'has_labels': True,
        'evaluation': evaluation.to_dict()
    })


# =============================================================================
# SINGLE REVIEW PREDICTION
# =============================================================================

@analysis_bp.route('/predict-single', methods=['POST'])
def predict_single_review():
    """Preprocess and predict a single review."""
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400

    text = data['text']

    if not isinstance(text, str) or not text.strip():
        return jsonify({'error': 'Teks ulasan harus berupa string yang tidak kosong'}), 400
    pipeline = load_final_pipeline()
    version = preprocessing_version(pipeline)
    preprocessed = preprocess_full(text, version=version)
    pred, status = predict_processed(pipeline, [preprocessed['final']])[0]
    label = normalize_label(pred)

    # Detect aspects
    aspects = detect_aspects_for_review(text, label)
    model_version = json.loads(FINAL_EVALUATION_PATH.read_text(encoding='utf-8-sig'))['model_version']

    return jsonify({
        'success': True,
        'original': text,
        'preprocessing_steps': {
            'cleaning': preprocessed['cleaned'],
            'case_folding': preprocessed['case_folded'],
            'tokenizing': preprocessed['tokenized'],
            'normalization': preprocessed['normalized'],
            'negation': preprocessed['negation'],
            'stopwords': preprocessed['stopwords'],
            'stemming': preprocessed['stemmed'],
            'final': preprocessed['final']
        },
        'predicted_label': label,
        'prediction_status': status,
        'model_version': model_version,
        'tfidf': next(feature_rows([preprocessed['final']], details=True)),
        'preprocessing_version': version,
        'detected_aspects': aspects['detected_aspects']
    })


# =============================================================================
# HELPERS
# =============================================================================

def _normalize_label(label) -> str:
    """Normalize label to the canonical lowercase class name."""
    return normalize_label(label)


# =============================================================================
# DASHBOARD STATS
# =============================================================================

@analysis_bp.route('/stats', methods=['GET'])
def get_stats():
    """Get dashboard statistics."""
    total_analyses = AnalysisSession.query.count()
    total_reviews = ReviewData.query.count()
    completed = AnalysisSession.query.filter_by(status='completed').count()

    # Distribution from latest completed analysis
    latest = AnalysisSession.query.filter(AnalysisSession.status.in_(['aspects_completed', 'completed'])).order_by(
        AnalysisSession.updated_at.desc()
    ).first()

    distribution = {'positif': 0, 'netral': 0, 'negatif': 0}
    if latest:
        for label, count in db.session.query(
            ReviewData.predicted_label,
            db.func.count(ReviewData.id)
        ).filter(
            ReviewData.analysis_id == latest.id,
            ReviewData.predicted_label.isnot(None)
        ).group_by(ReviewData.predicted_label).all():
            if label in distribution:
                distribution[label] = count

    aspect_distribution = aggregate_aspect_distribution([
        {'detected_aspects': [item.aspect_name], 'sentiment_label': item.sentiment}
        for item in latest.aspects
    ]) if latest else {}

    return jsonify({
        'success': True,
        'stats': {
            'total_analyses': total_analyses,
            'total_reviews': total_reviews,
            'completed_analyses': completed,
            'distribution': distribution,
            'latest_analysis': session_view(latest) if latest else None,
            'aspect_counts': dict((name, stats['total']) for name, stats in aspect_distribution.items()),
            'aspect_sentiment': aspect_distribution,
        }
    })


@analysis_bp.route('/stages', methods=['GET'])
def get_stages():
    """Get preprocessing stages info."""
    return jsonify({
        'success': True,
        'stages': [
            {'id': stage, 'name': STAGE_DISPLAY_NAMES.get(stage, stage)}
            for stage in STAGE_ORDER
        ]
    })
