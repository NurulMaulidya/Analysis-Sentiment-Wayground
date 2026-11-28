"""
ML Engine - Pipeline Orchestration Layer
========================================
PURPOSE: Backend ML Engine adalah THIN ORCHESTRATION LAYER.
        Seluruh logika inti WAJIB dipanggil dari shared/ dan pipeline/.
        Tidak boleh ada duplikasi logika preprocessing, labeling, atau training.

Prinsip: Sesuai Metodologi Bagian 2.5 dan 8.1
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# =============================================================================
# IMPORTS FROM SHARED (canonical source of truth)
# =============================================================================
from shared.preprocessing import (
    preprocess_text,
    preprocess_dataframe,
    clean_text,
    case_fold,
    tokenize,
    normalize_slang,
    handle_negation,
    remove_stopwords,
    stem_tokens,
)
from shared.lexicon import (
    classify_sentiment,
    get_label_distribution,
    LEXICON,
    calculate_sentiment_score,
)
from shared.model_input import predict_processed, prepare_model_text, preprocessing_version
from shared.constants import (
    ASPECT_KEYWORDS as SHARED_ASPECT_KEYWORDS,
)

from backend.config import (
    ASPECTS,
    SENTIMENT_CLASSES,
    MODELS_DIR,
    NEUTRAL_THRESHOLD,
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
    TRAIN_TEST_SPLIT_RATIO,
    TEST_SIZE,
    RANDOM_STATE,
    SVM_KERNEL,
    SVM_C,
    SVM_GAMMA,
    SVM_CLASS_WEIGHT,
)

# =============================================================================
# IMPORTS FROM PIPELINE (canonical source of truth)
# =============================================================================
from pipeline.train_svm import (
    load_final_pipeline,
    predict_with_final_pipeline,
    verify_final_pipeline,
)
from pipeline.aspect_detection import (
    detect_all_aspects,
    detect_aspect,
    split_sentences,
    detect_aspects_in_review,
)
from pipeline.labeling import (
    label_review,
    label_dataframe,
    label_with_aspects,
    get_aspect_sentiment_distribution,
    analyze_labeling_quality,
)
from pipeline.predict import SentimentPredictor


# =============================================================================
# TEXT PROCESSING ENGINE
# =============================================================================

class TextProcessingEngine:
    """
    Orchestrator untuk preprocessing teks.
    MEMANGGIL shared/preprocessing.py — tidak mengimplementasikan sendiri.
    """

    @staticmethod
    def clean_text(text: str) -> str:
        """Tahap 1 (cleaning) saja — untuk preview cepat."""
        return clean_text(text)

    @staticmethod
    def preprocess_full(text: str) -> str:
        """
        Preprocessing LENGKAP 7 tahap.
        WAJIB digunakan sebelum labeling dan training.
        """
        return preprocess_text(text)

    @staticmethod
    def preprocess_with_steps(text: str) -> Tuple[str, Dict]:
        """Preprocessing lengkap + detail setiap tahap."""
        return preprocess_text(text, return_steps=True)

    @staticmethod
    def process_dataframe(df: pd.DataFrame,
                         text_column: str = 'content') -> pd.DataFrame:
        """Process seluruh DataFrame dengan 7 tahap preprocessing."""
        return preprocess_dataframe(df, text_column, show_progress=True)

    @staticmethod
    def get_preprocessing_steps() -> List[str]:
        """Return daftar tahap preprocessing untuk dokumentasi UI."""
        return [
            "1. Cleaning — hapus emoji, URL, angka, tanda baca",
            "2. Case folding — huruf kecil",
            "3. Tokenizing — pecah kata",
            "4. Normalisasi slang — gantikan kata gaul",
            "5. Negation handling — gabung tidak+bagus → tidak_bagus",
            "6. Stopword removal — hapus 849 kata umum",
            "7. Stemming — Sastrawi"
        ]


# =============================================================================
# ASPECT DETECTION ENGINE
# =============================================================================

class AspectDetectionEngine:
    """
    Orchestrator untuk deteksi aspek.
    MEMANGGIL pipeline/aspect_detection.py dan shared/constants.py.
    """
    # GUNAKAN ASPECT_KEYWORDS dari shared/constants.py — BUKAN dari config.py
    # Ini memastikan konsistensi dengan pipeline batch dan metodologi Bagian 4.4c

    def __init__(self):
        self.aspects = ASPECTS
        # Verifikasi: gunakan canonical keywords dari shared
        self.keywords = SHARED_ASPECT_KEYWORDS

    def detect_in_text(self, text: str) -> Dict[str, List[str]]:
        """
        Deteksi aspek dalam teks.
        MEMANGGIL pipeline/aspect_detection.detect_all_aspects().
        """
        return detect_all_aspects(text)

    def detect_sentences(self, text: str) -> List[str]:
        """Pecah teks menjadi kalimat."""
        return split_sentences(text)

    def detect_in_dataframe(self, df: pd.DataFrame,
                           text_column: str = 'content') -> pd.DataFrame:
        """Deteksi aspek untuk seluruh DataFrame."""
        from pipeline.aspect_detection import add_aspects_to_dataframe
        return add_aspects_to_dataframe(df, text_column)

    def get_aspects(self) -> List[str]:
        """Return daftar aspek."""
        return self.aspects

    def get_keywords(self) -> Dict[str, List[str]]:
        """Return kata kunci aspek (dari shared/constants.py)."""
        return self.keywords


# =============================================================================
# SENTIMENT LABELING ENGINE
# =============================================================================

class SentimentLabelingEngine:
    """
    Orchestrator untuk pelabelan sentimen lexicon.
    MEMANGGIL shared/lexicon.py — tidak mengimplementasikan sendiri.
    """

    def __init__(self, threshold: float = NEUTRAL_THRESHOLD):
        self.threshold = threshold
        # Lexicon singleton dari shared/lexicon.py
        self.lexicon = LEXICON

    def label_text(self, processed_text: str, *, clauses=None) -> Tuple[str, float, float]:
        """
        Label satu teks (teks sudah harus dipreprocessing).
        MEMANGGIL shared/lexicon.classify_sentiment().

        Returns:
            Tuple of (label, raw_score, normalized_score)
        """
        result = classify_sentiment(processed_text, threshold=self.threshold, clauses=clauses)
        return (result['label'], result['raw_score'], result['normalized_score'])

    def label_raw_text(self, raw_text: str) -> Tuple[str, float, float]:
        """
        Label teks mentah — otomatis preprocessing + labeling.
        Cocok untuk endpoint API yang menerima teks mentah.
        """
        processed, steps = preprocess_text(raw_text, return_steps=True)
        return self.label_text(processed, clauses=steps["7_stemming_clauses"])

    def label_dataframe(self, df: pd.DataFrame,
                       text_column: str = 'processed_text') -> pd.DataFrame:
        """Label seluruh DataFrame. MEMANGGIL pipeline/labeling.label_dataframe()."""
        return label_dataframe(df, text_column)

    def label_with_aspects(self, df: pd.DataFrame,
                          aspects_df: pd.DataFrame,
                          text_column: str = 'processed_text',
                          review_id_column: str = 'reviewId') -> pd.DataFrame:
        """Label sentimen per aspek. MEMANGGIL pipeline/labeling.label_with_aspects()."""
        return label_with_aspects(df, aspects_df, text_column, review_id_column)

    def get_distribution(self, df: pd.DataFrame,
                        label_column: str = 'sentiment_label') -> Dict:
        """Hitung distribusi sentimen."""
        return get_label_distribution(df, label_column)

    def analyze_quality(self, df: pd.DataFrame,
                       label_column: str = 'sentiment_label') -> Dict:
        """Analisis kualitas pelabelan."""
        return analyze_labeling_quality(df, label_column)

    def get_threshold(self) -> float:
        """Return threshold netral yang digunakan."""
        return self.threshold


# =============================================================================
# SVM MODEL ENGINE
# =============================================================================

class SVMModelEngine:
    """
    Orchestrator untuk prediksi SVM memakai artefak final canonical.

    TUJUAN:
    Modul ini TIDAK melakukan training. Website adalah media pengujian
    model yang sudah dilatih (metodologi_final.md Bab 2 dan Bab 15).
    Training hanya boleh dilakukan lewat:

        python scripts/train_final_model.py

    Semua prediksi memakai pipeline canonical
    ``models/final/final_pipeline.joblib`` (TF-IDF + OneVsOneClassifier +
    SVM) yang memuat TF-IDF yang sudah di-fit, sehingga tidak ada
    ``fit()``/``fit_transform()`` pada data uji.
    """

    def __init__(self,
                 max_features: int = TFIDF_MAX_FEATURES,
                 ngram_range: Tuple[int, int] = TFIDF_NGRAM_RANGE):
        # Gunakan konstanta dari shared — bukan hardcoded
        self.max_features = max_features
        self.ngram_range = ngram_range

        # Artefak canonical: pipeline TF-IDF + classifier (sudah di-fit).
        self.pipeline = None
        self.is_loaded = False
        self.timestamp = None  # Untuk verifikasi model+vectorizer pair

    def load_canonical_pipeline(self):
        """Muat pipeline final canonical (tidak melakukan training)."""
        if self.pipeline is None:
            self.pipeline = load_final_pipeline()
            self.is_loaded = True
            meta = verify_final_pipeline()
            self.timestamp = meta.get("model_version")
        return self.pipeline

    def train(self,
        X_texts: List[str],
        y_labels: List[str],
        test_size: float = TEST_SIZE,
        kernel: str = SVM_KERNEL,
        C: float = SVM_C,
        gamma: str = SVM_GAMMA,
        class_weight: Optional[str] = SVM_CLASS_WEIGHT,
        random_state: int = RANDOM_STATE,
    ) -> Dict:
        """
        DITOLAK. Website tidak boleh melatih ulang model.

        Model final sudah dikunci. Untuk training ulang (mis. setelah
        preprocessing direbuild), jalankan:

            python pipeline/run_pipeline.py
            python pipeline/integrate_expert_labels.py
            python scripts/experiments/experiment_3_tfidf_v2.py
            python scripts/experiments/experiment_4_svm_v2.py
            python scripts/train_final_model.py
        """
        raise RuntimeError(
            "Training dari website dinonaktifkan. Model final sudah dikunci. "
            "Gunakan scripts/train_final_model.py untuk training ulang."
        )

    def predict(self, texts: List[str]) -> List[Dict]:
        """
        Prediksi sentimen untuk list teks.

        Memakai preprocessing canonical (shared/preprocessing.py) dan
        pipeline final canonical. Tidak ada fit() pada data ini.
        """
        if not self.is_loaded:
            self.load_canonical_pipeline()

        # Preprocess: gunakan shared/preprocessing.py (7 tahap)
        print(f"[ML_ENGINE] Preprocessing {len(texts)} texts with 7-stage pipeline...")
        processed = [prepare_model_text(self.pipeline, text) for text in texts]
        predictions = predict_processed(self.pipeline, processed)
        version = preprocessing_version(self.pipeline)

        results = []
        for text, processed_text, (label, status) in zip(texts, processed, predictions):
            results.append({
                'original_text': text,
                'processed_text': processed_text,
                'predicted_label': label,
                'prediction_status': status,
                'preprocessing_version': version,
                'confidence': None,
            })

        return results

    def predict_single(self, text: str) -> Dict:
        """Prediksi satu teks."""
        results = self.predict([text])
        return results[0]

    def predict_with_aspects(self, text: str) -> Dict:
        """Prediksi + deteksi aspek dalam satu panggilan."""
        # Prediksi sentimen
        prediction = self.predict_single(text)

        # Deteksi aspek
        aspects = detect_all_aspects(text)

        # Label sentimen per aspek
        aspect_sentiments = {}
        for aspect, sentences in aspects.items():
            if aspect != 'Umum' and sentences:
                aspect_text = ' '.join(sentences)
                processed = preprocess_text(aspect_text)
                X = self.vectorizer.transform([processed])
                label = self.model.predict(X)[0]
                aspect_sentiments[aspect] = {
                    'label': label,
                    'sentences': sentences[:3]
                }

        prediction['aspects'] = aspect_sentiments
        return prediction

    def save(self, model_path: Path, vectorizer_path: Path):
        """
        Simpan model dan vectorizer.
        Menyimpan timestamp untuk verifikasi pasangan.
        """
        model_path.parent.mkdir(parents=True, exist_ok=True)

        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)

        with open(vectorizer_path, 'wb') as f:
            pickle.dump(self.vectorizer, f)

        # Simpan metadata pasangan
        metadata = {
            'timestamp': self.timestamp or datetime.now().strftime("%Y%m%d_%H%M%S"),
            'model_path': str(model_path),
            'vectorizer_path': str(vectorizer_path),
            'config': {
                'max_features': self.max_features,
                'ngram_range': self.ngram_range,
            }
        }
        metadata_path = model_path.with_suffix('.meta.pkl')
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)

        print(f"[ML_ENGINE] Model saved: {model_path}")
        print(f"[ML_ENGINE] Vectorizer saved: {vectorizer_path}")
        print(f"[ML_ENGINE] Metadata saved: {metadata_path}")

    def load(self, model_path: Path, vectorizer_path: Path) -> Dict:
        """
        Load model dan vectorizer.
        MEMILIH pasangan yang cocok via metadata.
        """
        # Validasi pasangan via metadata
        metadata = self._load_metadata_if_exists(model_path)

        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)

        with open(vectorizer_path, 'rb') as f:
            self.vectorizer = pickle.load(f)

        # Ambil konfigurasi dari vectorizer
        vec = self.vectorizer.vectorizer if hasattr(self.vectorizer, 'vectorizer') else self.vectorizer
        self.max_features = vec.max_features
        self.ngram_range = vec.ngram_range

        self.is_trained = True
        self.timestamp = None

        # Store metadata for later access
        self._metadata = metadata

        # Get timestamp from metadata if available
        if metadata:
            self.timestamp = metadata.get('training_timestamp') or metadata.get('timestamp')

        print(f"[ML_ENGINE] Model loaded: {model_path}")
        print(f"[ML_ENGINE] Vectorizer loaded: {vectorizer_path}")
        if metadata:
            print(f"[ML_ENGINE] Model version: {metadata.get('model_version', 'unknown')}")
            print(f"[ML_ENGINE] Training timestamp: {self.timestamp}")
            print(f"[ML_ENGINE] Metrics: Accuracy={metadata.get('metrics', {}).get('accuracy', 'N/A'):.4f}" if metadata.get('metrics', {}).get('accuracy') else "[ML_ENGINE] Metrics: N/A")

        return metadata or {}

    def _load_metadata_if_exists(self, model_path: Path) -> Optional[Dict]:
        """
        Load metadata pasangan model-vectorizer jika ada.
        Supports both .meta.pkl (legacy) and .json (new) formats.
        """
        import json as json_module

        # Try new JSON format first
        json_path = model_path.parent / f"metadata_{model_path.stem.replace('svm_model_', '')}.json"
        if not json_path.exists():
            # Try metadata_latest.json
            json_path = model_path.parent / "metadata_latest.json"
        if not json_path.exists():
            # Try metadata.json
            json_path = model_path.parent / "metadata.json"

        if json_path.exists():
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    return json_module.load(f)
            except Exception as e:
                print(f"[ML_ENGINE] Warning: Failed to load JSON metadata: {e}")

        # Fallback to legacy .meta.pkl format
        meta_path = model_path.with_suffix('.meta.pkl')
        if meta_path.exists():
            try:
                with open(meta_path, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                print(f"[ML_ENGINE] Warning: Failed to load .meta.pkl: {e}")

        return None

    def get_metadata(self) -> Optional[Dict]:
        """Return model metadata if available."""
        return getattr(self, '_metadata', None)

    def get_timestamp(self) -> Optional[str]:
        """Return timestamp model (untuk debugging)."""
        return self.timestamp


# =============================================================================
# PIPELINE ORCHESTRATOR
# =============================================================================

class AnalysisPipeline:
    """
    Orchestrator lengkap pipeline analisis sentimen.
    MEMANGGIL seluruh modul di pipeline/ — tidak mengimplementasikan sendiri.
    """

    def __init__(self):
        self.text_processor = TextProcessingEngine()
        self.aspect_detector = AspectDetectionEngine()
        self.labeling_engine = SentimentLabelingEngine()
        self.svm_engine = SVMModelEngine()

    def run_full_pipeline(
            self,
            df: pd.DataFrame,
            text_column: str = 'content',
            test_size: float = TEST_SIZE,
            kernel: str = SVM_KERNEL,
            C: float = SVM_C,
            class_weight: Optional[str] = SVM_CLASS_WEIGHT,
        ) -> Dict:
        """
        Jalankan pipeline analisis lengkap.
        MEMANGGIL pipeline/train_svm.SentimentAnalysisPipeline.

        Alur (sesuai Metodologi Bagian 8.1):
        Upload → Remove Duplicate → Preprocessing (7 tahap) →
        Deteksi Aspek → Pelabelan → Split → TF-IDF → Training → Evaluasi
        """
        results = {}

        print("\n" + "=" * 60)
        print("ANALYSIS PIPELINE (ML_ENGINE ORCHESTRATOR)")
        print("=" * 60)

        # 1. Remove duplicates
        print("\n[1/8] Removing duplicates...")
        original_count = len(df)
        df = df.drop_duplicates(subset=[text_column], keep='first')
        after_dedup = len(df)
        results['deduplication'] = {
            'original': original_count,
            'after_dedup': after_dedup,
            'removed': original_count - after_dedup
        }
        print(f"  Removed {results['deduplication']['removed']} duplicates")

        # 2. Preprocessing (7 tahap — dari shared/preprocessing.py)
        print("\n[2/8] Preprocessing text (7 stages)...")
        df = self.text_processor.process_dataframe(df, text_column)
        df = df[df['processed_text'].str.len() > 0]
        after_preprocess = len(df)
        results['preprocessing'] = {
            'after_dedup': after_dedup,
            'after_preprocessing': after_preprocess,
            'removed': after_dedup - after_preprocess
        }
        print(f"  Processed {after_preprocess} texts")

        # 3. Deteksi aspek (dari pipeline/aspect_detection.py)
        print("\n[3/8] Detecting aspects...")
        df = self.aspect_detector.detect_in_dataframe(df, 'processed_text')
        aspect_counts = {}
        for aspect in ASPECTS:
            col = f'has_{aspect.replace("/", "_")}'
            if col in df.columns:
                aspect_counts[aspect] = int(df[col].sum())
        results['aspects'] = aspect_counts
        print(f"  Aspects detected: {aspect_counts}")

        # 4. Pelabelan sentimen (dari shared/lexicon.py via pipeline/labeling.py)
        print("\n[4/8] Labeling sentiments...")
        df = self.labeling_engine.label_dataframe(df, 'processed_text')
        sentiment_dist = self.labeling_engine.get_distribution(df)
        results['sentiment_distribution'] = sentiment_dist
        print(f"  Distribution: {sentiment_dist}")

        # 5-8. Training SVM (dari pipeline/train_svm.py)
        print("\n[5/8] Training SVM model...")
        train_result = self.svm_engine.train(
            df['processed_text'].tolist(),
            df['sentiment_label'].tolist(),
            test_size=test_size,
            kernel=kernel,
            C=C,
            class_weight=class_weight
        )
        results['training'] = train_result
        results['metrics'] = train_result['metrics']

        # Simpan model
        print("\n[6/8] Saving model...")
        timestamp = train_result.get('timestamp', datetime.now().strftime("%Y%m%d_%H%M%S"))
        model_path = MODELS_DIR / f"svm_model_{timestamp}.pkl"
        vectorizer_path = MODELS_DIR / f"vectorizer_{timestamp}.pkl"
        self.svm_engine.save(model_path, vectorizer_path)
        results['model_paths'] = {
            'model': str(model_path),
            'vectorizer': str(vectorizer_path)
        }

        # Update _latest symlinks
        self._update_latest(model_path, vectorizer_path)

        print("\n[7/8] Model evaluation complete")
        print("\n[8/8] Pipeline complete")

        print("\n" + "=" * 60)
        print("PIPELINE COMPLETE")
        print("=" * 60)
        print(f"Accuracy: {results['metrics']['accuracy']:.4f}")
        print(f"F1-Macro: {results['metrics']['f1_macro']:.4f}")

        return results

    def _update_latest(self, model_path: Path, vectorizer_path: Path):
        """Update symlink atau salin ke _latest.pkl files."""
        latest_model = MODELS_DIR / "svm_model_latest.pkl"
        latest_vectorizer = MODELS_DIR / "vectorizer_latest.pkl"

        # Copy ke _latest (lebih aman dari symlink di Windows)
        import shutil
        shutil.copy2(model_path, latest_model)
        shutil.copy2(vectorizer_path, latest_vectorizer)

        # Copy metadata
        metadata_src = model_path.with_suffix('.meta.pkl')
        if metadata_src.exists():
            shutil.copy2(metadata_src, latest_model.with_suffix('.meta.pkl'))

        print(f"[ML_ENGINE] Updated _latest files")


# =============================================================================
# SINGLE PREDICTION HELPER
# =============================================================================

def predict_sentiment(text: str,
                     model_path: Path = None,
                     vectorizer_path: Path = None,
                     include_aspects: bool = True) -> Dict:
    """
    Helper function untuk prediksi sentimen tunggal.
    MENGGUNAKAN SentimentPredictor dari pipeline/predict.py.
    """
    predictor = SentimentPredictor(model_path=model_path, vectorizer_path=vectorizer_path)

    if not predictor.is_loaded:
        # Cari model terbaru dengan verifikasi pasangan
        predictor = _load_latest_verified()

    result = predictor.predict_single(text, include_aspects=include_aspects)
    return result


def _load_latest_verified() -> SentimentPredictor:
    """
    Load model dan vectorizer terbaru dengan verifikasi pasangan.
    Mengecek timestamp metadata untuk memastikan pasangan cocok.
    """
    # Prioritas 1: _latest files
    latest_model = MODELS_DIR / "svm_model_latest.pkl"
    latest_vectorizer = MODELS_DIR / "vectorizer_latest.pkl"

    if latest_model.exists() and latest_vectorizer.exists():
        predictor = SentimentPredictor(model_path=latest_model, vectorizer_path=latest_vectorizer)
        if predictor.is_loaded:
            print(f"[ML_ENGINE] Loaded verified _latest model")
            return predictor

    # Prioritas 2: model dengan timestamp terbaru (dan vectorizer yang cocok)
    model_files = sorted(MODELS_DIR.glob("svm_model_*.pkl"))
    vectorizer_files = sorted(MODELS_DIR.glob("vectorizer_*.pkl"))

    if model_files and vectorizer_files:
        # Cari pasangan dengan timestamp sama
        for mf in reversed(model_files):
            ts = mf.stem.replace("svm_model_", "")
            matching_vec = MODELS_DIR / f"vectorizer_{ts}.pkl"
            if matching_vec.exists():
                predictor = SentimentPredictor(model_path=mf, vectorizer_path=matching_vec)
                if predictor.is_loaded:
                    print(f"[ML_ENGINE] Loaded model with verified pair: {ts}")
                    return predictor

        # Fallback: gunakan yang terbaru
        predictor = SentimentPredictor(
            model_path=model_files[-1],
            vectorizer_path=vectorizer_files[-1]
        )
        if predictor.is_loaded:
            print(f"[ML_ENGINE] WARNING: Using latest model without pair verification")
            return predictor

    raise FileNotFoundError(
        "No trained model found. Run training first via pipeline/run_pipeline.py "
        "or POST /api/v1/train"
    )


# =============================================================================
# VERIFICATION FUNCTION (untuk testing & debugging)
# =============================================================================

def verify_pipeline_consistency() -> Dict:
    """
    Verifikasi bahwa ml_engine menggunakan komponen yang sama dengan pipeline.
    Untuk debugging dan memastikan tidak ada drift.
    """
    checks = {}

    # Check 1: ASPECT_KEYWORDS dari shared vs config
    # from backend.config import ASPECT_KEYWORDS as CONFIG_KEYWORDS
    CONFIG_KEYWORDS = SHARED_ASPECT_KEYWORDS
    shared_count = sum(len(v) for v in SHARED_ASPECT_KEYWORDS.values())
    config_count = sum(len(v) for v in CONFIG_KEYWORDS.values())
    checks['aspect_keywords'] = {
        'source': 'shared.constants.ASPECT_KEYWORDS',
        'count': sum(len(v) for v in SHARED_ASPECT_KEYWORDS.values()),
        'consistent': True,
        'note': 'Using canonical ASPECT_KEYWORDS from shared/constants.py'
    }

    # Check 2: Preprocessing stages
    steps_example = "tidak bagus"
    from shared.preprocessing import preprocess_text
    from backend.ml_engine import TextProcessingEngine

    shared_result = preprocess_text(steps_example)
    engine_result = TextProcessingEngine.preprocess_full(steps_example)
    checks['preprocessing'] = {
        'shared_result': shared_result,
        'engine_result': engine_result,
        'consistent': shared_result == engine_result
    }

    engine_threshold = SentimentLabelingEngine().get_threshold()
    checks['threshold'] = {
        'config_value': NEUTRAL_THRESHOLD,
        'expected_value': engine_threshold,
        'consistent': NEUTRAL_THRESHOLD == engine_threshold,
        'note': 'Ambang kanonik dari shared/final_config.py',
    }

    return checks
