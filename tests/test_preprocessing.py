"""
Unit Tests for Preprocessing Module
====================================
Tests all 7 preprocessing stages according to methodology.

RUN: python -m pytest tests/test_preprocessing.py -v
"""

import pytest
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from shared.preprocessing import (
    clean_text,
    case_fold,
    tokenize,
    normalize_slang,
    handle_negation,
    remove_stopwords,
    stem_tokens,
    preprocess_text
)


class TestCleaning:
    """Test Tahap 1: Cleaning"""

    def test_remove_url(self):
        """URLs should be removed"""
        assert clean_text("Visit https://example.com now") == "Visit now"
        assert clean_text("Check www.test.com") == "Check"

    def test_remove_emoji(self):
        """Emoji should be removed"""
        result = clean_text("Great app! 😊")
        assert "😊" not in result

    def test_remove_numbers(self):
        """Numbers should be removed"""
        result = clean_text("I have 3 apples and 5 oranges")
        assert "3" not in result
        assert "5" not in result

    def test_remove_punctuation(self):
        """Punctuation should be removed"""
        result = clean_text("Hello, world! How are you?")
        assert "," not in result
        assert "!" not in result
        assert "?" not in result

    def test_whitespace_normalization(self):
        """Multiple whitespaces should be normalized"""
        result = clean_text("Hello    world")
        assert "  " not in result


class TestCaseFolding:
    """Test Tahap 2: Case Folding"""

    def test_lowercase(self):
        """All text should be lowercase"""
        assert case_fold("HELLO") == "hello"
        assert case_fold("HeLLo WoRLd") == "hello world"


class TestTokenizing:
    """Test Tahap 3: Tokenizing"""

    def test_split_words(self):
        """Text should be split into words"""
        tokens = tokenize("hello world")
        assert tokens == ["hello", "world"]

    def test_multiple_spaces(self):
        """Multiple spaces should not create empty tokens"""
        tokens = tokenize("hello   world")
        assert "hello" in tokens
        assert "world" in tokens


class TestNormalization:
    """Test Tahap 4: Normalisasi Slang"""

    def test_normalize_slang(self):
        """Slang should be normalized"""
        tokens = ["bgt", "gak", "ga", "bener"]
        normalized = normalize_slang(tokens)
        # Check that normalization happened
        assert len(normalized) > 0

    def test_normalize_list_input(self):
        """normalize_slang should accept list input"""
        tokens = ["bgt"]
        result = normalize_slang(tokens)
        assert isinstance(result, list)


class TestNegationHandling:
    """Test Tahap 5: Negation Handling"""

    def test_negation_combined(self):
        """Negation words should be combined with next word"""
        tokens = ["tidak", "bagus"]
        result = handle_negation(tokens)
        assert "tidak_bagus" in result
        assert "bagus" not in result

    def test_negation_belum_matches_thesis_table(self):
        assert handle_negation(["belum", "stabil"]) == ["belum_stabil"]

    def test_negation_at_end(self):
        """Negation at end of text should be kept alone"""
        tokens = ["saya", "tidak"]
        result = handle_negation(tokens)
        assert "tidak" in result

    def test_no_negation(self):
        """Words without negation should be unchanged"""
        tokens = ["aplikasi", "bagus"]
        result = handle_negation(tokens)
        assert "aplikasi" in result
        assert "bagus" in result


class TestStopwordRemoval:
    """Test Tahap 6: Stopword Removal"""

    def test_remove_common_stopwords(self):
        """Common stopwords should be removed"""
        tokens = ["aplikasi", "yang", "sangat", "bagus"]
        result = remove_stopwords(tokens)
        assert result == ["aplikasi", "bagus"]

    def test_keep_negation_words(self):
        """Negation words should be preserved"""
        tokens = ["tidak_bagus", "sangat"]
        result = remove_stopwords(tokens, exclude_negations=True)
        assert "tidak_bagus" in result


class TestStemming:
    """Test Tahap 7: Stemming"""

    def test_stem_returns_list(self):
        """stem_tokens should return list"""
        tokens = ["membantu", "belajar"]
        result = stem_tokens(tokens)
        assert isinstance(result, list)

    def test_stem_reduces_length(self):
        """Stemming should reduce word length"""
        tokens = ["membantu"]
        result = stem_tokens(tokens)
        # Stemmed word should be shorter or equal
        if result:
            assert len(result[0]) <= len(tokens[0])


class TestFullPipeline:
    """Test pipeline lengkap (7 tahap)"""

    def test_positive_review(self):
        """Positive review should have positive-related words"""
        text = "Aplikasinya bagus sekali, sangat membantu belajar"
        result = preprocess_text(text)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_negative_review(self):
        """Negative review with negation"""
        text = "Tidak bagus, error terus"
        result = preprocess_text(text)
        assert isinstance(result, str)
        assert "tidak_bagus" in result or "bagus" not in result

    def test_empty_text(self):
        """Empty text should return empty string"""
        result = preprocess_text("")
        assert result == ""

    def test_with_return_steps(self):
        """With return_steps=True, should return both result and steps"""
        result, steps = preprocess_text("test", return_steps=True)
        assert isinstance(result, str)
        assert isinstance(steps, dict)
        assert "1_cleaning" in steps
        assert "2_case_folding" in steps
        assert "3_tokenizing" in steps
        assert "4_normalization" in steps
        assert "5_negation" in steps
        assert "6_stopwords" in steps
        assert "7_stemming" in steps

    def test_slang_normalization_in_pipeline(self):
        """Slang should be normalized in full pipeline"""
        text = "Aplikasi ini bgt helpful, gak ribet"
        result = preprocess_text(text)
        # Check that slang was normalized
        assert isinstance(result, str)
        assert "bgt" not in result.lower() or "banget" in result.lower()


class TestNegationPreservation:
    """Test critical: Negation must NOT be removed by stopword removal"""

    def test_tidak_bagus_preserved(self):
        """'tidak bagus' must become 'tidak_bagus' NOT just 'bagus'"""
        text = "Aplikasi ini tidak bagus"
        result, steps = preprocess_text(text, return_steps=True)

        # Check negation step preserved the negation
        negation_step = steps.get("5_negation", [])
        assert "tidak_bagus" in negation_step

        # Final result should NOT have 'bagus' alone if negation was correctly handled
        final_tokens = result.split()
        # 'tidak_bagus' should be present, 'bagus' alone should not
        assert any("tidak_bagus" in token for token in final_tokens) or "bagus" not in final_tokens


def test_example_from_thesis_table_4_18():
    text = "Aplikasi ini BAGUS!!! Tapi gak bisa digunakan 🙂"
    final, steps = preprocess_text(text, return_steps=True)
    assert steps["1_cleaning"] == "Aplikasi ini BAGUS Tapi gak bisa digunakan"
    assert steps["2_case_folding"] == "aplikasi ini bagus tapi gak bisa digunakan"
    assert steps["3_tokenizing"] == ["aplikasi", "ini", "bagus", "tapi", "gak", "bisa", "digunakan"]
    assert steps["4_normalization"] == ["aplikasi", "ini", "bagus", "tapi", "tidak", "bisa", "digunakan"]
    assert steps["5_negation"] == ["aplikasi", "ini", "bagus", "tapi", "tidak_bisa", "digunakan"]
    assert steps["6_stopwords"] == ["aplikasi", "bagus", "tidak_bisa", "digunakan"]
    assert steps["7_stemming"] == ["aplikasi", "bagus", "tidak_bisa", "guna"]
    assert final == "aplikasi bagus tidak_bisa guna"


@pytest.mark.parametrize(("raw", "expected", "label"), [
    ("tidak terlalu bagus", "tidak_terlalu_bagus", "Negatif"),
    ("gak bisa login", "tidak_bisa login", "Negatif"),
    ("tolong perbaiki iklannya", "tolong perbaiki iklan", "Negatif"),
    ("tolong di perbaiki", "tolong diperbaiki", "Negatif"),
    ("soalnya menarik, tapi aplikasinya sering crash", "soal menarik aplikasi sering crash", "Netral"),
    ("tidak. bagus", "tidak bagus", "Positif"),
    ("seru parah", "seru parah", "Positif"),
    ("aplikasi ini digunakan di kelas", "aplikasi guna kelas", "Netral"),
    ("siswa masuk dengan kode", "siswa masuk kode", "Netral"),
    ("aplikasinya tidak ada iklan", "aplikasi tidak_ada iklan", "Positif"),
])
def test_meaning_sensitive_preprocessing(raw, expected, label):
    from shared.lexicon import classify_sentiment

    processed, steps = preprocess_text(raw, return_steps=True)
    assert processed == expected
    assert classify_sentiment(processed, clauses=steps["7_stemming_clauses"])["label"] == label


def test_lexicon_phrase_and_oov_use_same_matcher():
    from shared.lexicon import LEXICON, calculate_sentiment_score, get_oov_tokens

    tokens = ["tolong", "perbaiki"]
    assert LEXICON.match_tokens(tokens) == [(tuple(tokens), -2.5)]
    assert calculate_sentiment_score(tokens) == -2.5
    assert get_oov_tokens(tokens) == []
    assert get_oov_tokens(["tolong", "perbaiki", "zztidakdikenal"]) == ["zztidakdikenal"]


@pytest.mark.parametrize(("raw", "expected", "label"), [
    ("bantuu bangett", "bantu banget", "Positif"),
    ("berguna untuk belajar", "berguna untuk ajar", "Positif"),
    ("hasil belajar ga kesimpen", "hasil ajar tidak_tersimpan", "Negatif"),
    ("tolong min perbaikannya", "tolong min perbaikan", "Negatif"),
    ("jaringan bagus, tapi aplikasi tidak user friendly", "jaring_bagus aplikasi tidak_user_friendly", "Negatif"),
    ("sinyal saya bagus", "sinyal_bagus", "Netral"),
    ("aplikasi suka ngestuck", "aplikasi sering stuck", "Negatif"),
    ("semoga aja aplikasinya bagus", "moga saja aplikasi_bagus", "Netral"),
])
def test_v3_preserves_meaning_for_lexicon_scoring(raw, expected, label):
    from pipeline.labeling import label_review

    assert preprocess_text(raw) == expected
    assert label_review(raw)[0] == label


@pytest.mark.parametrize(("rows", "message"), [
    ("kata_uji\t-2\n", "Bobot"),
    ("kata_uji\tnan\n", "Bobot"),
    ("kata_uji\t2\nkata_uji\t3\n", "duplikat"),
    ("kata_uji\t2\textra\n", "2 kolom"),
])
def test_lexicon_rejects_invalid_entries(tmp_path, rows, message):
    from shared.lexicon import _read_lexicon_file

    path = tmp_path / "positive.tsv"
    path.write_text("word\tweight\n" + rows, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        _read_lexicon_file(path, "positive")


def test_curated_aspects_preserve_specific_context():
    from pipeline.aspect_detection import detect_aspect
    from backend.services.aspect_service import detect_aspect_in_sentence

    assert detect_aspect("Aplikasi ini bagus") == []
    assert detect_aspect("soalnya menarik, tapi aplikasinya sering crash") == ["Materi/Konten", "Performa Teknis"]
    assert detect_aspect_in_sentence("gagal log-in") == ["Kemudahan Akses"]


def test_versioned_constants_keep_both_preprocessing_profiles():
    from shared import constants
    from shared import preprocessing

    assert preprocessing.ACTIVE_DICTIONARY_PATHS == constants.ACTIVE_DICTIONARY_PATHS
    assert all(path.is_file() for path in constants.ACTIVE_DICTIONARY_PATHS)
    assert constants.CONTEXT_NORMALIZATION_DICT_PATH in constants.ACTIVE_DICTIONARY_PATHS
    assert preprocessing.ALL_STOPWORDS == constants.get_all_stopwords()
    assert preprocessing.preprocess_text("Aplikasi ini sangat bagus") == "aplikasi bagus"
    assert preprocessing.preprocess_text("jaringan bagus, tidak user friendly", version=constants.SKRIPSI_V2_VERSION) == (
        "jaring bagus tidak_user friendly"
    )
    assert preprocessing.preprocess_text("Aplikasi ini sangat bagus", version=constants.LEGACY_VERSION) == (
        "aplikasi sangat bagus"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
