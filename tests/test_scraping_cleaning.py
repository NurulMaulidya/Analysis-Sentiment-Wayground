import pandas as pd

from pipeline import run_pipeline, scraper
from pipeline.clean_data import clean_with_details
from shared.constants import FINAL_OUTPUT_COLUMNS, LEGACY_VERSION, PREPROCESSING_VERSION


def test_scraping_selects_dates_before_removing_empty_and_duplicate_content():
    rows = pd.DataFrame({
        "reviewId": ["before", "same", "same", "copy", "empty", "after", "end", "english"],
        "content": ["Bagus", "Bagus", "Seru", "  BAGUS  ", "\u200b", "Kuis", "Kuis", "This is very good"],
        "at": ["2023-12-31 23:59:59", "2024-01-01 00:00:00", "2026-05-01",
               "2026-06-30", "2026-06-30", "2026-06-30T17:00:00Z",
               "2026-06-30T16:59:59.999Z", "2026-06-30"],
    })
    snapshot, rejected = scraper.filter_indonesian_reviews(rows)
    assert rejected["reviewId"].tolist() == ["english"]
    selected = scraper.filter_research_period(snapshot)
    kept, audit = scraper.deduplicate_with_details(selected)

    assert kept["reviewId"].tolist() == ["same", "same", "end"]
    assert audit.loc[3, "status"] == "DROP_DUPLICATE_CONTENT"
    assert audit.loc[3, "matched_source_row"] == 2
    assert audit.loc[4, "status"] == "DROP_EMPTY_CONTENT"


def test_pagination_keeps_multiple_versions_of_the_same_review_id(monkeypatch):
    batches = iter([
        ([{"reviewId": "same", "content": "Bagus", "at": "2026-07-01"}], "next"),
        ([{"reviewId": "same", "content": "Seru", "at": "2026-06-30"},
          {"reviewId": "same", "content": "Bermanfaat", "at": "2026-06-01"}], None),
    ])
    calls = []

    def fetch_batch(**kwargs):
        calls.append(kwargs["continuation_token"])
        return next(batches)

    monkeypatch.setattr(scraper, "fetch_batch", fetch_batch)
    monkeypatch.setattr(scraper, "REQUEST_DELAY_SECONDS", 0)
    reviews, metadata = scraper.collect_pass()
    assert calls == [None, "next"]
    assert metadata["stop_reason"] == "no_continuation_token"
    df = scraper.reviews_to_dataframe(reviews, valid_ratings_only=False)
    assert df["reviewId"].tolist() == ["same"] * 3
    assert scraper.filter_research_period(df)["content"].tolist() == ["Seru", "Bermanfaat"]


def test_scraping_audit_with_repeated_id_and_empty_review(tmp_path, monkeypatch, capsys):
    rows = [
        {"reviewId": "001", "content": "Bagus", "at": "2024-01-01", "score": 5},
        {"reviewId": "001", "content": "Seru", "at": "2026-06-30", "score": 5},
        {"reviewId": "002", "content": "BAGUS", "at": "2026-06-30", "score": 5},
        {"reviewId": "003", "content": None, "at": "2026-06-30", "score": 4},
        {"reviewId": "004", "content": "Kuis", "at": "2026-07-01", "score": 5},
    ]
    monkeypatch.setattr(scraper, "collect_pass", lambda: (rows, {
        "pass_name": "GLOBAL", "reviews": len(rows), "batches": 2, "retries": 0,
        "oldest_date": "2024-01-01", "newest_date": "2026-07-01", "stop_reason": "empty_batch",
    }))
    assert scraper.main(tmp_path) == 0
    live_output = capsys.readouterr().out
    assert scraper.audit_existing_snapshots(tmp_path) == 0
    replay_output = capsys.readouterr().out
    sections = (
        "WAYGROUND / QUIZIZZ GOOGLE PLAY REVIEW SCRAPER",
        "[PASS 1] SCRAPING GLOBAL",
        "DATA HASIL SCRAPING",
        "[STAGE 1] VALIDASI BAHASA INDONESIA",
        "VALIDASI COVERAGE",
        "[STAGE 2] FILTER PERIODE PENELITIAN",
        "DATA SETELAH FILTER PERIODE",
        "[STAGE 3] REMOVE DUPLICATE",
        "DATA SETELAH REMOVE DUPLICATE",
        "[STAGE 4] MENYIAPKAN DATA AKHIR",
        "RINGKASAN SELEKSI",
        "RINGKASAN HASIL SCRAPING",
    )
    for output in (live_output, replay_output):
        positions = [output.index(section) for section in sections]
        assert positions == sorted(positions)
        assert "=" * 80 in output
        assert "Stop reason              : empty_batch" in output
        assert "Distribusi rating" in output
        assert "Duplicate content        : 1" in output
        assert "Baris tambahan dengan reviewId sama yang dipertahankan : 1" in output
        assert "DROP_DUPLICATE_CONTENT" in output
        assert scraper.OUTPUT_MANIFEST.name in output
    assert f"[SAVED] {tmp_path / scraper.OUTPUT_FINAL.name}" in live_output
    assert f"[FILE] {tmp_path / scraper.OUTPUT_FINAL.name}" in replay_output

    final = pd.read_csv(tmp_path / scraper.OUTPUT_FINAL.name)
    assert final.columns.tolist() == FINAL_OUTPUT_COLUMNS == ["tanggal", "content", "rating", "appVersion", "reviewId"]

    report = pd.read_csv(tmp_path / scraper.OUTPUT_AUDIT.name, dtype={"reviewId": str})
    assert report["status"].tolist() == [
        "KEEP_FINAL", "KEEP_FINAL", "DROP_DUPLICATE_CONTENT", "DROP_EMPTY_CONTENT", "DROP_PERIOD",
    ]
    assert report.loc[2, "matched_source_row"] == 1
    assert report.loc[report["status"].eq("KEEP_FINAL"), "reviewId"].tolist() == ["001", "001"]
    archive = tmp_path / "data_terhapus" / "scraping"
    drops = pd.read_csv(archive / "semua.csv", dtype={"reviewId": str, "matched_reviewId": str})
    assert drops["reviewId"].tolist() == ["002", "003", "004"]
    assert drops.loc[0, "matched_reviewId"] == "001"
    assert pd.read_csv(archive / "01_rating_tidak_valid.csv").empty
    assert pd.read_csv(archive / "00_indeks_file.csv")["jumlah"].tolist() == [0, 0, 1, 1, 1]


def test_scraping_snapshot_distinguishes_unavailable_drops_from_zero_rows(tmp_path):
    snapshot = pd.DataFrame({"reviewId": ["a", "b", "c"], "content": ["Bagus", "bagus", "Seru"],
                             "at": ["2024-01-01", "2026-06-30", "2026-07-01"],
                             "rating": [5, 5, 5], "appVersion": ["8.20"] * 3})
    source = tmp_path / "input.csv"
    snapshot.to_csv(source, index=False)
    output = tmp_path / "hasil"
    assert scraper.rebuild_from_raw(source, output) == 0
    assert scraper.audit_existing_snapshots(output) == 0
    archive = output / "data_terhapus" / "scraping"
    index = pd.read_csv(archive / "00_indeks_file.csv")
    assert index["jumlah"].iloc[:2].isna().all()
    assert index["jumlah"].iloc[2:].tolist() == [1, 0, 1]


def test_stage2_runs_cleaning_after_preprocessing(tmp_path):
    df = pd.DataFrame({
        "reviewId": ["same", "same", "copy", "empty"],
        "content": ["bagus", "seru", "bagus!", "123"],
    })
    cleaned = run_pipeline.stage2(df, force=True, output_dir=tmp_path)
    preprocessed = run_pipeline.read_auto(tmp_path / "stage2_preprocessed_all.csv", keep_default_na=False)
    audit = run_pipeline.read_auto(tmp_path / "stage2_audit_cleaning.csv", keep_default_na=False)

    assert len(preprocessed) == len(df)
    assert cleaned["reviewId"].tolist() == ["same", "same"]
    assert cleaned["processed_text"].tolist() == ["bagus", "seru"]
    assert audit["status"].tolist() == [
        "KEEP_CLEANED", "KEEP_CLEANED", "DROP_DUPLICATE_PROCESSED_TEXT", "DROP_EMPTY_AFTER_PREPROCESSING",
    ]
    assert audit.loc[2, "matched_source_row"] == "1"
    assert audit.loc[2, "matched_reviewId"] == "same"
    rerun, _ = clean_with_details(cleaned)
    pd.testing.assert_frame_equal(rerun, cleaned)
    archive = tmp_path / "data_terhapus"
    candidates = pd.read_csv(archive / "preprocessing" / "semua.csv", keep_default_na=False)
    removed = pd.read_csv(archive / "cleaning" / "semua.csv", keep_default_na=False)
    assert candidates["reviewId"].tolist() == ["empty"]
    assert candidates["tahap_pertama_kosong"].tolist() == ["1_cleaning"]
    assert removed["reviewId"].tolist() == ["copy", "empty"]
    (archive / "cleaning" / "semua.csv").unlink()
    assert len(run_pipeline.stage2(df, force=False, output_dir=tmp_path)) == 2
    assert len(pd.read_csv(archive / "cleaning" / "semua.csv")) == 2


def test_standalone_preprocessing_and_cleaning_export_compatible_audits(tmp_path, monkeypatch, capsys):
    import sys

    from pipeline import clean_data
    from shared import preprocessing

    source = tmp_path / "input.csv"
    preprocessed = tmp_path / "preprocessed.csv"
    cleaned = tmp_path / "cleaned.csv"
    pd.DataFrame({"reviewId": ["001", "002", "003", "004"], "content": ["Bagus!", "bagus", "123", ""],
                  "appVersion": ["8.20"] * 4}).to_csv(source, sep=";", index=False)
    monkeypatch.setattr(sys, "argv", ["preprocessing.py", "--input", str(source), "--output", str(preprocessed),
                                      "--no-progress"])
    preprocessing.main()
    summary = run_pipeline.read_auto(tmp_path / "stage2_ringkasan_preprocessing.csv")
    assert summary["jumlah_baris"].tolist() == [4] * 7
    assert summary["menjadi_kosong"].sum() == 1
    assert "RINGKASAN PER TAHAP PREPROCESSING" in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["clean_data.py", "--input", str(preprocessed), "--output", str(cleaned)])
    clean_data.main()
    final = run_pipeline.read_auto(cleaned)
    assert final["reviewId"].tolist() == ["001"] and final["appVersion"].tolist() == ["8.20"]
    archive = tmp_path / "data_terhapus"
    removed = pd.read_csv(archive / "cleaning" / "semua.csv", dtype={"reviewId": str, "matched_reviewId": str})
    assert removed["reviewId"].tolist() == ["002", "003", "004"]
    assert removed.loc[0, "matched_reviewId"] == "001"
    assert len(pd.read_csv(archive / "preprocessing" / "00_masukan_kosong.csv")) == 1
    assert "RINGKASAN SELEKSI CLEANING" in capsys.readouterr().out


def test_stage3_and_labeling_cli_use_the_same_zero_threshold_for_all_versions(tmp_path, monkeypatch):
    import sys
    from pipeline import labeling
    from shared.lexicon import LEXICON

    monkeypatch.setitem(LEXICON._single_weights, "kataujibatas", -0.5)
    dataset = pd.DataFrame({
        "reviewId": ["001", "002"], "processed_text": ["kataujibatas", "kataujibatas"],
        "preprocessing_version": [PREPROCESSING_VERSION, LEGACY_VERSION],
    })
    stage3_path = tmp_path / "pipeline_labels.csv"
    monkeypatch.setattr(run_pipeline, "STAGE3", stage3_path)
    staged = run_pipeline.stage3(dataset, force=True)
    assert staged["sentiment_label_inset"].tolist() == ["Negatif", "Negatif"]

    cleaned_path = tmp_path / "cleaned.csv"
    labeled_path = tmp_path / "cli_labels.csv"
    dataset.iloc[[0]].to_csv(cleaned_path, sep=";", index=False)
    monkeypatch.setattr(sys, "argv", ["labeling.py", "--input", str(cleaned_path), "--output", str(labeled_path)])
    assert labeling.main() == 0
    labeled = pd.read_csv(labeled_path, dtype={"reviewId": str})
    assert labeled["sentiment_label"].tolist() == ["Negatif"]
    assert labeled["labeling_signature"].tolist() == staged["labeling_signature"].iloc[:1].tolist()
    assert labeled["reviewId"].tolist() == ["001"]
    assert "Threshold Netral: 0.0" in labeled_path.with_name("cli_labels_report.txt").read_text(encoding="utf-8")


def test_stage3_refreshes_cache_for_different_lexicon(tmp_path, monkeypatch):
    from pipeline.labeling import labeling_signature

    data = pd.DataFrame({"reviewId": ["001"], "content": ["Bagus"], "processed_text": ["bagus"]})
    stale = data.assign(sentiment_label="Negatif", labeling_signature="versi-lama")
    path = tmp_path / "stage3.csv"
    stale.to_csv(path, index=False)
    monkeypatch.setattr(run_pipeline, "STAGE3", path)

    actual = run_pipeline.stage3(data, force=False)

    assert actual["sentiment_label"].tolist() == ["Positif"]
    assert actual["labeling_signature"].tolist() == [labeling_signature()]


def test_stage5_refreshes_split_when_labels_change(tmp_path, monkeypatch):
    for name, filename in (
        ("STAGE3_FINAL", "stage3.csv"), ("STAGE5_DEV", "dev.csv"),
        ("STAGE5_HOLDOUT", "holdout.csv"), ("STAGE5_META", "split.json"),
    ):
        monkeypatch.setattr(run_pipeline, name, tmp_path / filename)

    data = pd.DataFrame({
        "reviewId": [f"id{i}" for i in range(15)],
        "processed_text": [f"ulasan {i}" for i in range(15)],
        "sentiment_label_final": ["Positif", "Netral", "Negatif"] * 5,
    })
    run_pipeline.save_csv(data, run_pipeline.STAGE3_FINAL)
    run_pipeline.stage5_split(False)
    data.loc[[0, 1], "sentiment_label_final"] = ["Netral", "Positif"]
    run_pipeline.save_csv(data, run_pipeline.STAGE3_FINAL)

    development, holdout = run_pipeline.stage5_split(False)

    recovered = pd.concat([development, holdout]).sort_values("dataset_index")
    assert recovered["sentiment_label_final"].tolist() == data["sentiment_label_final"].tolist()


def test_resume_stage3_integrates_and_stops_before_aspects(monkeypatch):
    visited = []
    monkeypatch.setattr(run_pipeline, "read_auto", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(run_pipeline, "stage3", lambda df, force: visited.append("automatic"))
    monkeypatch.setattr(run_pipeline, "ensure_integrated_stage3", lambda df, force: visited.append("expert"))
    monkeypatch.setattr(run_pipeline, "stage4", lambda force: visited.append("aspects"))

    run_pipeline.run(from_stage=3, stop_after=3)

    assert visited == ["automatic", "expert"]
