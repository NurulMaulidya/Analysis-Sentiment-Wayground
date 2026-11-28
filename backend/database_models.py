"""
Database Models - Sentiment Analysis Wayground
==============================================
SQLAlchemy models for the redesigned sentiment analysis website.
"""

from datetime import datetime
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class AnalysisSession(db.Model):
    """
    Main analysis session - tracks each upload/analysis.
    Each upload creates one session with all subsequent data linked to it.
    """
    __tablename__ = 'analysis_sessions'

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(255), nullable=False)
    filename = db.Column(db.String(255), nullable=False)
    filepath = db.Column(db.String(500), nullable=False)
    original_count = db.Column(db.Integer, default=0)
    dedup_count = db.Column(db.Integer, default=0)
    after_dedup_count = db.Column(db.Integer, default=0)
    has_actual_labels = db.Column(db.Boolean, default=False)
    label_column = db.Column(db.String(100))
    status = db.Column(db.String(50), default='uploaded')  # uploaded, deduplicated, preprocessing, analyzing, completed
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    reviews = db.relationship('ReviewData', backref='analysis_session', lazy=True, cascade='all, delete-orphan')
    aspects = db.relationship('AspectResult', backref='analysis_session', lazy=True, cascade='all, delete-orphan')
    evaluation = db.relationship('EvaluationResult', backref='analysis_session', uselist=False, cascade='all, delete-orphan')

    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'filename': self.filename,
            'filepath': self.filepath,
            'original_count': self.original_count,
            'dedup_count': self.dedup_count,
            'after_dedup_count': self.after_dedup_count,
            'has_actual_labels': self.has_actual_labels,
            'label_column': self.label_column,
            'status': self.status,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }


class ReviewData(db.Model):
    """
    Individual review with all preprocessing stages stored.
    Each review stores its state at every preprocessing step.
    """
    __tablename__ = 'review_data'

    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(db.Integer, db.ForeignKey('analysis_sessions.id'), nullable=False)
    original_content = db.Column(db.Text, nullable=False)

    # Preprocessing stages
    cleaned_text = db.Column(db.Text)
    case_folded_text = db.Column(db.Text)
    tokenized_tokens = db.Column(db.Text)  # JSON array
    normalized_tokens = db.Column(db.Text)  # JSON array
    negation_tokens = db.Column(db.Text)  # JSON array (after negation handling)
    stopwords_tokens = db.Column(db.Text)  # JSON array (after stopword removal)
    stemmed_tokens = db.Column(db.Text)  # JSON array (after stemming)
    final_processed_text = db.Column(db.Text)

    # Labels
    actual_label = db.Column(db.String(50))  # Ground truth if available
    predicted_label = db.Column(db.String(50))

    # Metadata
    is_duplicate = db.Column(db.Boolean, default=False)
    duplicate_of = db.Column(db.Integer, nullable=True)
    detected_aspects = db.Column(db.Text)  # JSON array
    is_correct = db.Column(db.Boolean, nullable=True)

    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        import json
        result = {
            'id': self.id,
            'analysis_id': self.analysis_id,
            'original_content': self.original_content,
            'cleaned_text': self.cleaned_text,
            'case_folded_text': self.case_folded_text,
            'tokenized_tokens': json.loads(self.tokenized_tokens) if self.tokenized_tokens else [],
            'normalized_tokens': json.loads(self.normalized_tokens) if self.normalized_tokens else [],
            'negation_tokens': json.loads(self.negation_tokens) if self.negation_tokens else [],
            'stopwords_tokens': json.loads(self.stopwords_tokens) if self.stopwords_tokens else [],
            'stemmed_tokens': json.loads(self.stemmed_tokens) if self.stemmed_tokens else [],
            'final_processed_text': self.final_processed_text,
            'actual_label': self.actual_label,
            'predicted_label': self.predicted_label,
            'is_duplicate': self.is_duplicate,
            'duplicate_of': self.duplicate_of,
            'detected_aspects': json.loads(self.detected_aspects) if self.detected_aspects else [],
            'is_correct': self.is_correct,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
        return result

    def to_comparison_dict(self):
        """For compare view - shows all stages."""
        import json
        return {
            'id': self.id,
            'original': self.original_content,
            'cleaning': self.cleaned_text,
            'case_folding': self.case_folded_text,
            'tokenizing': json.loads(self.tokenized_tokens) if self.tokenized_tokens else [],
            'normalization': json.loads(self.normalized_tokens) if self.normalized_tokens else [],
            'negation': json.loads(self.negation_tokens) if self.negation_tokens else [],
            'stopwords': json.loads(self.stopwords_tokens) if self.stopwords_tokens else [],
            'stemming': json.loads(self.stemmed_tokens) if self.stemmed_tokens else [],
            'final': self.final_processed_text,
            'predicted_label': self.predicted_label,
            'actual_label': self.actual_label
        }


class AspectResult(db.Model):
    """
    Aspect analysis results per review.
    """
    __tablename__ = 'aspect_results'

    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(db.Integer, db.ForeignKey('analysis_sessions.id'), nullable=False)
    review_id = db.Column(db.Integer, db.ForeignKey('review_data.id'), nullable=False)
    aspect_name = db.Column(db.String(100), nullable=False)
    sentences = db.Column(db.Text)  # JSON array of sentences
    sentiment = db.Column(db.String(50))  # Sentiment label from review
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        import json
        return {
            'id': self.id,
            'analysis_id': self.analysis_id,
            'review_id': self.review_id,
            'aspect_name': self.aspect_name,
            'sentences': json.loads(self.sentences) if self.sentences else [],
            'sentiment': self.sentiment,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class EvaluationResult(db.Model):
    """
    Evaluation metrics and results.
    """
    __tablename__ = 'evaluation_results'

    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(db.Integer, db.ForeignKey('analysis_sessions.id'), nullable=False, unique=True)
    metrics = db.Column(db.Text)  # JSON: {accuracy, precision_macro, recall_macro, f1_macro, f1_weighted}
    classification_report = db.Column(db.Text)  # JSON classification report
    confusion_matrix = db.Column(db.Text)  # JSON 2D array
    actual_vs_predicted = db.Column(db.Text)  # JSON array of {actual, predicted, correct}
    correct_count = db.Column(db.Integer, default=0)
    incorrect_count = db.Column(db.Integer, default=0)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        import json
        return {
            'id': self.id,
            'analysis_id': self.analysis_id,
            'metrics': json.loads(self.metrics) if self.metrics else {},
            'classification_report': json.loads(self.classification_report) if self.classification_report else {},
            'confusion_matrix': json.loads(self.confusion_matrix) if self.confusion_matrix else [],
            'actual_vs_predicted': json.loads(self.actual_vs_predicted) if self.actual_vs_predicted else [],
            'correct_count': self.correct_count,
            'incorrect_count': self.incorrect_count,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


def init_db(app):
    """Initialize database with app context."""
    db.init_app(app)
    with app.app_context():
        db.create_all()


def get_db():
    """Get database instance."""
    return db
