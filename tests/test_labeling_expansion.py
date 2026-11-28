import pandas as pd
import pytest

from scripts.experiments.experiment_labeling_expansion import development_rows, document_frequencies, summarize_comparison
from shared.lexicon import LEXICON, classify_sentiment


def test_active_lexicon_has_balanced_polarities():
    assert len(LEXICON.positive_lexicon) == len(LEXICON.negative_lexicon) > 0
    assert LEXICON.positive_lexicon.keys().isdisjoint(LEXICON.negative_lexicon)


def test_expansion_preserves_baseline_spans_and_clause_boundaries():
    expanded = LEXICON.with_expansion({"penandauji bagus": -3, "penandauji keduauji": 2})
    known = classify_sentiment("bagus")["raw_score"]
    assert known > 0
    assert classify_sentiment("penandauji bagus", scorer=expanded)["raw_score"] == known
    assert classify_sentiment("penandauji keduauji")["raw_score"] == 0
    assert classify_sentiment("penandauji keduauji", scorer=expanded)["raw_score"] == 2
    assert classify_sentiment(
        "penandauji keduauji", clauses=[["penandauji"], ["keduauji"]], scorer=expanded
    )["raw_score"] == 0


def test_candidate_counts_exclude_expert_and_related_rows():
    reviews = pd.DataFrame({
        "reviewId": ["pakar", "pakar", "lain", "lain-2", "pengembangan"],
        "content": ["bagus", "teks berbeda", "Bagus", "baguus", "keduauji keduauji"],
        "processed_text": ["bagus", "penandauji", "bagus", "bagus", "keduauji keduauji"],
    })
    expert = pd.DataFrame({"Ulasan Asli": ["bagus"], "Label": ["Positif"]})
    mask = development_rows(reviews, expert, pd.Series(["Positif", "", "", "", ""]))
    assert mask.tolist() == [False, False, False, False, True]
    groups = reviews["processed_text"].map(lambda text: [text.split()])
    assert document_frequencies(groups[mask], {}) == {"keduauji": 1}


def test_summary_reports_exact_deltas_and_keeps_export_independent_of_ranking():
    rows = [
        {"mode": "baseline", "akurasi_pakar": 0.80, "macro_f1_pakar": 0.70, "f1_netral": 0.34},
        {"mode": "oov", "akurasi_pakar": 0.80, "macro_f1_pakar": 0.702, "f1_netral": 0.35},
        {"mode": "inset", "akurasi_pakar": 0.79, "macro_f1_pakar": 0.702, "f1_netral": 0.33},
    ]
    report = summarize_comparison(rows, {"Positif": 10, "Negatif": 8}, export_mode="baseline")
    assert report["mode_macro_f1_tertinggi"] == ["oov", "inset"]
    assert report["mode_ekspor"] == "baseline"
    assert report["jumlah_pakar_per_kelas"]["Netral"] == 0
    assert report["perubahan_terhadap_baseline_pp"]["oov"] == pytest.approx({
        "akurasi_pakar": 0.0, "macro_f1_pakar": 0.2, "f1_netral": 1.0,
    })
