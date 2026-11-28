import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from scripts.experiments.experiment_inset_expert import (
    assign_roles, compare_with_experts, read_original_inset, score_weak_validation, write_compiled_inset,
)
from shared.preprocessing import preprocess_text


def test_inset_normalization_takes_conservative_weight_and_excludes_conflicts(tmp_path):
    positive = tmp_path / "positive.tsv"
    negative = tmp_path / "negative.tsv"
    positive.write_text("word\tweight\nbagus\t3\nmanfaat\t2\nmanfaat\t4\n", encoding="utf-8")
    negative.write_text("word\tweight\nbagus\t-2\nburuk\t-4\n", encoding="utf-8")
    weights, audit = read_original_inset(((positive, 1), (negative, -1)))
    assert weights == {"manfaat": 2, "buruk": -4}
    assert audit["sumber"]["positive.tsv"]["duplikat_mentah"] == 1
    assert audit["konflik_normalisasi"] == {"bagus": [-2, 3]}


def test_training_excludes_expert_reviews_and_their_processed_aliases():
    reviews = pd.DataFrame({
        "reviewId": ["first", "second", "third", "fourth", "fifth"],
        "content": ["Bagus!", "bagus", "Bug", "Kuis sekolah", "Belajar"],
    })
    reviews["processed_text"] = reviews["content"].map(preprocess_text)
    expert = pd.DataFrame({"Ulasan Asli": ["Bagus!", "Bug"], "Label": ["Positif", "Negatif"]})
    gold = pd.Series(["Positif", "", "Negatif", "", ""])
    roles = assign_roles(reviews, [0, 1, 3], expert, gold)
    assert roles.tolist() == ["pembanding_pakar_development", "development_dikeluarkan_karena_pakar",
                              "uji_pakar_holdout", "latih_label_inset", "holdout_tanpa_pakar"]


def test_compiled_lexicon_accepts_a_scored_entry_named_kata(tmp_path):
    scorer = write_compiled_inset(tmp_path, {"seru": 2, "kata": -1})
    assert scorer.get_combined_lexicons() == {"seru": 2, "kata": -1}


def test_expert_evaluation_counts_abstention_in_same_reference_cohort():
    model = Pipeline([("tfidf", TfidfVectorizer()), ("classifier", SVC(kernel="linear"))])
    model.fit(["kasar", "soal", "bagus"], ["negatif", "netral", "positif"])
    frame = pd.DataFrame({"dataset_index": [1, 2, 3], "reviewId": ["a", "b", "c"],
                          "processed_text": ["kasar", "di_luar_kosakata", "bagus"],
                          "label_pakar": ["negatif", "netral", "positif"],
                          "label_inset": ["negatif", "netral", "positif"], "skor_inset": [-1, 0, 1]})
    rows, report = compare_with_experts(frame, model)
    assert rows.iloc[1]["prediksi_svm"] == "tanpa_prediksi"
    assert report["ulasan"] == 3 and report["svm_tanpa_prediksi"] == 1
    assert report["inset"]["accuracy"] == 1.0 and report["tfidf_svm"]["accuracy"] == 2 / 3
    assert report["tfidf_svm"]["confusion_matrix"][1][-1] == 1
    assert score_weak_validation(model, ["kasar", "soal", "bagus"], frame["label_pakar"]) == 1.0
