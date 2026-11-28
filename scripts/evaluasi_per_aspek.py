"""Diagnostik kesesuaian model per aspek terhadap label otomatis leksikon."""
import pandas as pd
import numpy as np
import json
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    f1_score, precision_recall_fscore_support
)
from collections import Counter
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from shared.constants import SENTIMENT_CLASSES, ASPECTS
from scripts.final_config import (
    FINAL_MODEL_CONFIG,
    RANDOM_STATE,
    NEUTRAL_THRESHOLD,
)

# Parameter model final diambil dari single source of truth
# (shared/final_config.py), bukan ditulis ulang di sini.
_TFIDF_CONFIG = FINAL_MODEL_CONFIG["tfidf"]
_SVM_CONFIG = FINAL_MODEL_CONFIG["svm"]

TFIDF_MAX_FEATURES = _TFIDF_CONFIG["max_features"]
TFIDF_NGRAM_RANGE = _TFIDF_CONFIG["ngram_range"]
TFIDF_SUBLINEAR_TF = _TFIDF_CONFIG["sublinear_tf"]
SVM_KERNEL = _SVM_CONFIG["kernel"]
SVM_C = _SVM_CONFIG["C"]
SVM_GAMMA = _SVM_CONFIG["gamma"]

from pipeline.labeling import LABELING_METHOD, label_review


# ============================================================================
# CONFIGURATION
# ============================================================================

SPLIT_RATIO = 0.8  # 80:20 sesuai metodologi


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def calculate_metrics(y_true, y_pred, classes=['Positif', 'Netral', 'Negatif']):
    """Hitung metrik evaluasi lengkap."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'precision_macro': precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)[0],
        'recall_macro': precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)[1],
    }

    # Per-class metrics
    report = classification_report(y_true, y_pred, labels=classes, output_dict=True, zero_division=0)
    for cls in classes:
        if cls in report:
            metrics[cls] = {
                'precision': report[cls]['precision'],
                'recall': report[cls]['recall'],
                'f1': report[cls]['f1-score'],
                'support': int(report[cls]['support'])
            }

    return metrics


def get_sentiment_distribution(labels):
    """Hitung distribusi sentimen."""
    counter = Counter(labels)
    total = len(labels)
    dist = {}
    for label in SENTIMENT_CLASSES:
        count = counter.get(label, 0)
        dist[label] = {
            'count': count,
            'percentage': (count / total * 100) if total > 0 else 0
        }
    return dist


# ============================================================================
# MAIN EVALUATION
# ============================================================================

def main():
    print("="*80)
    print("DIAGNOSTIK MODEL PER ASPEK TERHADAP LABEL OTOMATIS")
    print("="*80)
    print()

    # =========================================================================
    # 1. LOAD DATA
    # =========================================================================
    print("="*80)
    print("BAGIAN 1: LOAD DATA")
    print("="*80)

    data_path = Path('data/pipeline_output/stage3_final_labeled.csv')

    if not data_path.exists():
        print(f"[ERROR] File tidak ditemukan: {data_path}")
        return

    df = pd.read_csv(data_path)
    print(f"[OK] Loaded {len(df)} reviews")

    df_aspects = create_aspect_detail(df)
    print(f"[OK] Dibuat {len(df_aspects)} pasangan kalimat-aspek dengan T={NEUTRAL_THRESHOLD:g}")
    print()

    # =========================================================================
    # 2. DISTRIBUSI SENTIMEN KESELURUHAN
    # =========================================================================
    print("="*80)
    print("BAGIAN 2: DISTRIBUSI SENTIMEN KESELURUHAN (Lexicon-Based)")
    print("="*80)

    dist = get_sentiment_distribution(df['sentiment_label'].tolist())
    total = len(df)

    print(f"\nTotal Reviews: {total}")
    print(f"Metode: {LABELING_METHOD}, T={NEUTRAL_THRESHOLD:g}")
    print()
    print(f"{'Kelas':<12} {'Jumlah':>10} {'Persentase':>12}")
    print("-"*40)
    for label in SENTIMENT_CLASSES:
        d = dist.get(label, {'count': 0, 'percentage': 0})
        bar = "=" * int(d['percentage'] / 5)
        print(f"{label:<12} {d['count']:>10} {d['percentage']:>10.1f}% {bar}")

    print()

    # Label pakar tersedia pada unit ulasan, sedangkan diagnostik memakai unit kalimat-aspek.
    expert_labels = df["sentiment_label_expert"].dropna()
    print(f"Label pakar tingkat ulasan: {len(expert_labels)}")
    print("Target diagnostik per aspek: label otomatis leksikon.")
    print()

    aspect_results = {}

    for aspect in ASPECTS:
        print(f"\n{'='*40}")
        print(f"ASPEK: {aspect}")
        print(f"{'='*40}")

        # Filter data untuk aspek ini
        aspect_data = df_aspects[df_aspects['aspect'] == aspect].copy()

        if aspect_data.empty:
            print(f"  [INFO] Tidak ada data untuk aspek ini")
            aspect_results[aspect] = {'status': 'no_data', 'samples': 0}
            continue

        sentences = aspect_data['sentence'].tolist()
        # Gunakan aspect_sentiment_label untuk label independen
        labels = aspect_data['aspect_sentiment_label'].tolist()

        print(f"  Total kalimat: {len(sentences)}")

        # Distribusi sentimen aspek
        aspect_dist = get_sentiment_distribution(labels)
        print(f"  Distribusi sentimen:")
        for label in SENTIMENT_CLASSES:
            d = aspect_dist.get(label, {'count': 0, 'percentage': 0})
            print(f"    {label}: {d['count']} ({d['percentage']:.1f}%)")

        # Skip jika terlalu sedikit data
        if len(sentences) < 50:
            print(f"  [INFO] Data terlalu sedikit (< 50), tidak dilakukan training")
            aspect_results[aspect] = {
                'status': 'insufficient_data',
                'samples': len(sentences),
                'distribution': aspect_dist
            }
            continue

        # Split data
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                sentences, labels,
                test_size=1-SPLIT_RATIO,
                random_state=RANDOM_STATE,
                stratify=labels
            )
        except ValueError as e:
            # Handle when stratify fails due to class imbalance
            X_train, X_test, y_train, y_test = train_test_split(
                sentences, labels,
                test_size=1-SPLIT_RATIO,
                random_state=RANDOM_STATE
            )

        print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

        # Vectorize
        vectorizer = TfidfVectorizer(
            max_features=TFIDF_MAX_FEATURES,
            ngram_range=tuple(TFIDF_NGRAM_RANGE),
            sublinear_tf=TFIDF_SUBLINEAR_TF,
            min_df=2,
            max_df=0.9
        )

        try:
            X_train_vec = vectorizer.fit_transform(X_train)
            X_test_vec = vectorizer.transform(X_test)
        except Exception as e:
            print(f"  [ERROR] Vectorization gagal: {e}")
            aspect_results[aspect] = {'status': 'vectorization_error', 'error': str(e)}
            continue

        # Cross-validation
        cv_folds = min(5, min(len(set(y_train)), 5))
        if cv_folds >= 2:
            skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
            clf = SVC(
                kernel=SVM_KERNEL,
                C=SVM_C,
                gamma=SVM_GAMMA,
                random_state=RANDOM_STATE,
                probability=True
            )

            try:
                cv_scores = cross_val_score(
                    clf, X_train_vec, y_train,
                    cv=skf, scoring='f1_macro', n_jobs=-1
                )
                cv_f1_mean = cv_scores.mean()
                cv_f1_std = cv_scores.std()
                print(f"  CV F1 (macro): {cv_f1_mean:.4f} +/- {cv_f1_std:.4f}")
            except Exception as e:
                print(f"  [WARN] Cross-validation gagal: {e}")
                cv_f1_mean = None
                cv_f1_std = None
        else:
            cv_f1_mean = None
            cv_f1_std = None

        # Train dan evaluate
        try:
            clf = SVC(
                kernel=SVM_KERNEL,
                C=SVM_C,
                gamma=SVM_GAMMA,
                random_state=RANDOM_STATE,
                probability=True
            )
            clf.fit(X_train_vec, y_train)
            y_pred = clf.predict(X_test_vec)

            # Metrics
            metrics = calculate_metrics(y_test, y_pred)

            print(f"  Test Accuracy: {metrics['accuracy']:.4f}")
            print(f"  Test F1 (macro): {metrics['f1_macro']:.4f}")
            print()
            print(f"  Per-Class Metrics:")
            print(f"  {'Kelas':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
            print(f"  {'-'*52}")
            for label in SENTIMENT_CLASSES:
                if label in metrics:
                    m = metrics[label]
                    print(f"  {label:<12} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1']:>10.4f} {m['support']:>10}")

            # Confusion Matrix
            cm = confusion_matrix(y_test, y_pred, labels=SENTIMENT_CLASSES)
            print()
            print(f"  Confusion Matrix:")
            print(f"  {'Actual/Pred':<20} {'Pos':>8} {'Net':>8} {'Neg':>8}")
            print(f"  {'-'*48}")
            for i, label in enumerate(SENTIMENT_CLASSES):
                print(f"  {label:<20} {cm[i][0]:>8} {cm[i][1]:>8} {cm[i][2]:>8}")

            aspect_results[aspect] = {
                'status': 'complete',
                'samples': len(sentences),
                'train_samples': len(X_train),
                'test_samples': len(X_test),
                'distribution': aspect_dist,
                'cv_f1_mean': cv_f1_mean,
                'cv_f1_std': cv_f1_std,
                'test_accuracy': metrics['accuracy'],
                'test_f1_macro': metrics['f1_macro'],
                'test_precision_macro': metrics['precision_macro'],
                'test_recall_macro': metrics['recall_macro'],
                'per_class': metrics,
                'confusion_matrix': cm.tolist()
            }

        except Exception as e:
            print(f"  [ERROR] Training/evaluation gagal: {e}")
            aspect_results[aspect] = {'status': 'error', 'error': str(e)}

    print()

    # =========================================================================
    # 5. RINGKASAN EVALUASI
    # =========================================================================
    print("="*80)
    print("BAGIAN 5: RINGKASAN EVALUASI PER ASPEK")
    print("="*80)

    print()
    print(f"{'Aspek':<25} {'Samples':>10} {'CV F1':>10} {'Test F1':>10} {'Status':>15}")
    print("-"*75)

    for aspect in ASPECTS:
        if aspect in aspect_results:
            r = aspect_results[aspect]
            status = r.get('status', 'unknown')
            samples = r.get('samples', 0)
            cv_f1 = r.get('cv_f1_mean')
            test_f1 = r.get('test_f1_macro')

            cv_str = f"{cv_f1:.4f}" if cv_f1 is not None else "N/A"
            test_str = f"{test_f1:.4f}" if test_f1 else "N/A"

            print(f"{aspect:<25} {samples:>10} {cv_str:>10} {test_str:>10} {status:>15}")

    print()

    # =========================================================================
    # 6. SIMPAN HASIL
    # =========================================================================
    print("="*80)
    print("BAGIAN 6: SIMPAN HASIL EVALUASI")
    print("="*80)

    output_dir = Path('data/pipeline_output')
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save per-aspect results
    result_path = output_dir / 'per_aspect_evaluation.json'
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(aspect_results, f, indent=2, ensure_ascii=False)
    print(f"[OK] Hasil disimpan: {result_path}")

    # Save summary CSV
    summary_rows = []
    for aspect, data in aspect_results.items():
        if data.get('status') == 'complete':
            row = {
                'aspect': aspect,
                'samples': data.get('samples', 0),
                'train_samples': data.get('train_samples', 0),
                'test_samples': data.get('test_samples', 0),
                'cv_f1_mean': data.get('cv_f1_mean'),
                'cv_f1_std': data.get('cv_f1_std'),
                'test_accuracy': data.get('test_accuracy'),
                'test_f1_macro': data.get('test_f1_macro'),
                'test_precision_macro': data.get('test_precision_macro'),
                'test_recall_macro': data.get('test_recall_macro'),
            }
            for label in SENTIMENT_CLASSES:
                if label in data.get('per_class', {}):
                    pc = data['per_class'][label]
                    row[f'{label}_precision'] = pc.get('precision')
                    row[f'{label}_recall'] = pc.get('recall')
                    row[f'{label}_f1'] = pc.get('f1')
                    row[f'{label}_support'] = pc.get('support')
            summary_rows.append(row)

    if summary_rows:
        df_summary = pd.DataFrame(summary_rows)
        csv_path = output_dir / 'per_aspect_evaluation_summary.csv'
        df_summary.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"[OK] Ringkasan disimpan: {csv_path}")

    print()
    print("="*80)
    print("EVALUASI SELESAI")
    print("="*80)


def create_aspect_detail(df):
    """Buat ulang detail aspek dengan ambang dan klausa dari scorer kanonik."""
    from pipeline.aspect_detection import detect_all_aspects

    print("[INFO] Membuat aspek detail dari data...")

    records = []
    for idx, row in df.iterrows():
        content = row.get('content', '')
        if not content:
            continue

        review_id = row.get('reviewId', idx)
        review_label = row.get('sentiment_label', 'Netral')
        review_score = row.get('sentiment_score', 0)

        aspects = detect_all_aspects(content)

        for aspect, sentences in aspects.items():
            if aspect != 'Umum' and sentences:
                for sentence in sentences:
                    label, score, _ = label_review(sentence)

                    records.append({
                        'reviewId': review_id,
                        'aspect': aspect,
                        'sentence': sentence,
                        'content': content,
                        'aspect_sentiment_label': label,
                        'aspect_sentiment_score': score,
                        'review_sentiment_label': review_label,
                        'review_sentiment_score': review_score
                    })

    df_aspects = pd.DataFrame(records)

    # Save to file
    output_path = Path('data/pipeline_output/stage4_aspects_detail.csv')
    df_aspects.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"[OK] File aspek disimpan: {output_path}")

    return df_aspects


if __name__ == "__main__":
    main()
