"""
Aspect Detection Service
========================
Handles aspect detection for reviews.
Uses keyword-based detection with sentence-level analysis.
"""

from typing import List, Dict, Any, Optional

from shared.constants import ASPECTS
from pipeline.aspect_detection import (
    detect_all_aspects,
    detect_aspect as detect_aspect_in_sentence,
    split_sentences,
)


# =============================================================================
# REVIEW-LEVEL DETECTION
# =============================================================================

def detect_aspects_for_review(review_text: str, sentiment_label: Optional[str] = None) -> Dict[str, Any]:
    """
    Detect aspects for a review and return structured results.

    Args:
        review_text: Full review text
        sentiment_label: Optional sentiment label for the review

    Returns:
        Dict with:
        - detected_aspects: List of aspect names found
        - aspect_details: Dict mapping aspect to matched sentences
        - general_sentences: Sentences without detected aspects
    """
    all_detected = detect_all_aspects(review_text)

    detected_aspects = [aspect for aspect in ASPECTS if all_detected.get(aspect)]
    aspect_details = {}
    general_sentences = all_detected.get("Umum", [])

    for aspect in detected_aspects:
        aspect_details[aspect] = {
            'sentences': all_detected[aspect],
            'count': len(all_detected[aspect])
        }

    return {
        'detected_aspects': detected_aspects,
        'aspect_details': aspect_details,
        'general_sentences': general_sentences,
        'sentiment_label': sentiment_label,
        'has_aspects': len(detected_aspects) > 0
    }


def detect_aspects_batch(reviews: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Detect aspects for multiple reviews.

    Args:
        reviews: List of dicts with 'content' and optional 'sentiment_label'

    Returns:
        List of aspect detection results
    """
    results = []
    for review in reviews:
        content = review.get('content') or review.get('original_content') or review.get('text', '')
        sentiment = review.get('sentiment_label') or review.get('label')
        result = detect_aspects_for_review(content, sentiment)
        results.append(result)

    return results


# =============================================================================
# AGGREGATION
# =============================================================================

def aggregate_aspect_distribution(results: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    """
    Aggregate aspect distribution across multiple reviews.

    Args:
        results: List of aspect detection results

    Returns:
        Dict mapping aspect to sentiment counts
    """
    distribution = {
        aspect: {'positif': 0, 'netral': 0, 'negatif': 0, 'total': 0}
        for aspect in ASPECTS
    }

    for result in results:
        sentiment = (result.get('sentiment_label') or '').lower()
        for aspect in result.get('detected_aspects', []):
            if aspect in distribution:
                distribution[aspect]['total'] += 1
                if sentiment == 'positif':
                    distribution[aspect]['positif'] += 1
                elif sentiment == 'netral':
                    distribution[aspect]['netral'] += 1
                elif sentiment == 'negatif':
                    distribution[aspect]['negatif'] += 1

    return distribution


def get_aspect_summary(
    distribution: Dict[str, Dict[str, int]],
    reviews_with_aspects: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Generate summary statistics for aspect distribution.

    Args:
        distribution: Aspect distribution dict
        reviews_with_aspects: Number of DISTINCT reviews that have at least
            one aspect detected. Karena satu ulasan dapat masuk ke beberapa
            aspek, jumlah kemunculan aspek (total_aspect_mentions) dapat lebih
            besar daripada jumlah ulasan unik. Nilai ini harus dihitung dari
            data review, bukan dari jumlah aspek.

    Returns:
        Summary with counts and percentages
    """
    total_aspects = sum(d['total'] for d in distribution.values())

    if reviews_with_aspects is None:
        # Fallback konservatif: dipakai hanya bila pemanggil tidak
        # menyediakan jumlah ulasan unik.
        reviews_with_aspects = sum(1 for d in distribution.values() if d['total'] > 0)

    summary = {
        'total_reviews_with_aspects': int(reviews_with_aspects),
        'total_aspect_mentions': total_aspects,
        'aspects': {}
    }

    # Per-aspect stats
    for aspect, counts in distribution.items():
        pct = (counts['total'] / total_aspects * 100) if total_aspects > 0 else 0
        summary['aspects'][aspect] = {
            'count': counts['total'],
            'percentage': round(pct, 2),
            'positif': counts['positif'],
            'netral': counts['netral'],
            'negatif': counts['negatif']
        }

    return summary
