"""Bandingkan empat konfigurasi labeling pada ulasan pakar yang sama."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from pipeline.integrate_expert_labels import match_expert_labels, normalize_text, prepare_expert, read_table
from pipeline.labeling import label_dataframe
from scripts.audit_oov import FUNCTION_WORDS, MIN_CANDIDATE_FREQUENCY, classify_candidate
from shared.constants import (
    ACTIVE_NEGATIONS,
    BASE_DIR,
    NEGATIVE_LEXICON_PATH,
    POSITIVE_LEXICON_PATH,
    PREPROCESSING_VERSION,
    SENTIMENT_CLASSES,
)
from shared.dataset_io import detect_delimiter
from shared.final_config import NEUTRAL_THRESHOLD
from shared.lexicon import LEXICON
from shared.preprocessing import NEGATION_MODIFIERS, preprocess_text

INSET_DIR = BASE_DIR / "data" / "lexicon" / "inset_original"
INSET_REPO = "https://github.com/fajri91/InSet"
DEFAULT_INPUT = BASE_DIR / "data" / "pipeline_output" / "stage2_preprocessed_new.csv"
DEFAULT_EXPERT = BASE_DIR / "dataset" / "Hasil_Validasi_Pakar.tsv"
DEFAULT_OUTPUT = BASE_DIR / "output" / "runs" / "labeling-expansion-500-v2"
CONTEXTUAL_TERMS = {"soal", "soalnya", "soal jawab", "muat", "sering", "lama", "tarik", "kata", "banget"}
DOMAIN_TERMS = {"aplikasi", "app", "game", "guru", "kelas", "kuis", "quiz", "quizizz", "sekolah", "siswa", "wayground"}


def read_reviews(path):
    reviews = pd.read_csv(path, sep=detect_delimiter(path), encoding="utf-8-sig", dtype=str, keep_default_na=False)
    required = {"reviewId", "content", "processed_text", "processed_clauses", "preprocessing_version"}
    if missing := required - set(reviews):
        raise ValueError(f"Kolom dataset stage 2 kurang: {sorted(missing)}")
    if set(reviews["preprocessing_version"]) != {PREPROCESSING_VERSION}:
        raise ValueError(f"Dataset harus menggunakan preprocessing {PREPROCESSING_VERSION}.")
    clauses = reviews["processed_clauses"].map(json.loads)
    for row, (text, groups) in enumerate(zip(reviews["processed_text"], clauses), start=2):
        if not text or " ".join(token for group in groups for token in group) != text:
            raise ValueError(f"Teks kosong atau klausa tidak cocok dengan processed_text pada baris {row}.")
    return reviews, clauses


def read_inset_candidates(paths, excluded_terms):
    known = LEXICON.get_combined_lexicons()
    excluded = excluded_terms | {preprocess_text(term) for term in excluded_terms}
    weights = defaultdict(set)
    source_terms = defaultdict(set)
    stats = Counter()
    for path, sign in paths:
        seen = set()
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
            if reader.fieldnames != ["word", "weight"]:
                raise ValueError(f"Header TSV InSet tidak valid: {path}")
            for row in reader:
                term = (row["word"] or "").strip().casefold()
                weight = int(row["weight"])
                if None in row or not term or not 1 <= weight * sign <= 5:
                    raise ValueError(f"Entri InSet tidak valid pada {path.name}:{reader.line_num}")
                stats["baris_sumber"] += 1
                stats["kata_mentah_berulang"] += int(term in seen)
                seen.add(term)
                normalized, steps = preprocess_text(term, return_steps=True)
                if not normalized or len(steps["7_stemming_clauses"]) != 1:
                    stats["kosong_atau_lintas_klausa"] += 1
                elif term in excluded or normalized in excluded:
                    stats["kata_kontekstual_dikecualikan"] += 1
                elif normalized in known:
                    stats["sudah_ada_di_baseline"] += 1
                else:
                    weights[normalized].add(weight)
                    source_terms[normalized].add(term)

    conflicts = {term for term, values in weights.items() if min(values) < 0 < max(values)}
    stats["konflik_polaritas_normalisasi"] = len(conflicts)
    stats["kunci_dengan_beberapa_bobot"] = sum(len(values) > 1 for values in weights.values())
    candidates = {term: min(values, key=abs) for term, values in weights.items() if term not in conflicts}
    return candidates, source_terms, stats


def development_rows(reviews, expert, expert_labels):
    prepared, _ = prepare_expert(expert)
    matched = expert_labels.isin(SENTIMENT_CLASSES)
    protected_ids = set(prepared["_expert_review_id"]) | set(reviews.loc[matched, "reviewId"].str.strip())
    protected_content = set(prepared["_expert_text_norm"]) | set(reviews.loc[matched, "content"].map(normalize_text))
    protected_processed = set(reviews.loc[matched, "processed_text"])
    protected_processed.update(preprocess_text(text) for text in prepared["_expert_text_norm"].unique())

    return ~(
        matched
        | reviews["reviewId"].str.strip().isin(protected_ids - {""})
        | reviews["content"].map(normalize_text).isin(protected_content)
        | reviews["processed_text"].isin(protected_processed)
    )


def document_frequencies(clauses, inset_candidates):
    counts = Counter()
    max_span = max((len(term.split()) for term in inset_candidates), default=1)
    for groups in clauses:
        observed = set()
        for group in groups:
            unweighted = []
            for span, weight in LEXICON.match_tokens(group):
                if weight:
                    unweighted.clear()
                    continue
                for token in span:
                    unweighted.append(token)
                    observed.add(token)
                    for length in range(2, min(max_span, len(unweighted)) + 1):
                        if (phrase := " ".join(unweighted[-length:])) in inset_candidates:
                            observed.add(phrase)
        counts.update(observed)
    return counts


def evaluate_mode(predictions, baseline_labels, expert_labels):
    matched = expert_labels.isin(SENTIMENT_CLASSES)
    labels = predictions["sentiment_label"]
    truth = expert_labels[matched]
    predicted = labels[matched]
    report = classification_report(truth, predicted, labels=SENTIMENT_CLASSES, output_dict=True, zero_division=0)
    changed = labels.ne(baseline_labels)
    return {
        "akurasi_pakar": accuracy_score(truth, predicted),
        "macro_f1_pakar": report["macro avg"]["f1-score"],
        "presisi_netral": report["Netral"]["precision"],
        "recall_netral": report["Netral"]["recall"],
        "f1_netral": report["Netral"]["f1-score"],
        "label_berubah_total": int(changed.sum()),
        "koreksi_pakar": int((baseline_labels[matched].ne(truth) & predicted.eq(truth)).sum()),
        "kesalahan_baru_pakar": int((baseline_labels[matched].eq(truth) & predicted.ne(truth)).sum()),
        **{label.lower(): int(labels.eq(label).sum()) for label in SENTIMENT_CLASSES},
    }, {
        "laporan_kelas": report,
        "matriks_kebingungan": confusion_matrix(truth, predicted, labels=SENTIMENT_CLASSES).tolist(),
    }


def file_identity(path):
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def summarize_comparison(rows, expert_support, export_mode=None):
    baseline = next(row for row in rows if row["mode"] == "baseline")
    best_score = max(row["macro_f1_pakar"] for row in rows)
    return {
        "kriteria_peringkat": "macro_f1_pakar",
        "mode_macro_f1_tertinggi": [row["mode"] for row in rows if row["macro_f1_pakar"] == best_score],
        "jumlah_pakar_per_kelas": {label: int(expert_support.get(label, 0)) for label in SENTIMENT_CLASSES},
        "perubahan_terhadap_baseline_pp": {row["mode"]: {
            metric: 100 * (row[metric] - baseline[metric])
            for metric in ("akurasi_pakar", "macro_f1_pakar", "f1_netral")
        } for row in rows},
        "mode_ekspor": export_mode,
    }


def render_comparison(rows, comparison, export_path):
    def percent(value):
        return f"{value:.2%}".replace(".", ",")

    def points(value):
        return f"{value:+.2f}".replace(".", ",")

    best_modes = comparison["mode_macro_f1_tertinggi"]
    best = next(row for row in rows if row["mode"] in best_modes)
    support = comparison["jumlah_pakar_per_kelas"]
    lines = [
        "RINGKASAN HASIL UJI COBA LABELING",
        f"Pembanding pakar mencakup {sum(support.values()):,} ulasan. "
        + ", ".join(f"{label} {count:,}" for label, count in support.items()) + ".",
        f"Macro F1 pakar tertinggi {percent(best['macro_f1_pakar'])} pada mode {', '.join(best_modes)}.",
        "Perubahan terhadap baseline dinyatakan dalam poin persentase (pp).",
        "",
    ]
    for row in rows:
        mode = row["mode"]
        delta = comparison["perubahan_terhadap_baseline_pp"][mode]
        lines.append(
            f"{mode} | akurasi {percent(row['akurasi_pakar'])} ({points(delta['akurasi_pakar'])} pp) | "
            f"Macro F1 {percent(row['macro_f1_pakar'])} ({points(delta['macro_f1_pakar'])} pp) | "
            f"F1 Netral {percent(row['f1_netral'])} ({points(delta['f1_netral'])} pp)"
        )
        if mode != "baseline":
            lines.append(f"  {row['label_berubah_total']:,} label berubah pada seluruh ulasan. "
                         f"Pada set pakar, {row['koreksi_pakar']:,} koreksi dan "
                         f"{row['kesalahan_baru_pakar']:,} kesalahan baru.")
    if export_path is not None:
        lines.extend(["", f"Mode yang diminta lewat --export-mode adalah {comparison['mode_ekspor']}.",
                      f"CSV pelabelan eksperimen disimpan di {export_path}."])
    return "\n".join(lines)


def run(args):
    reviews, clauses = read_reviews(args.input)
    baseline = label_dataframe(reviews)
    expert, _ = read_table(args.expert)
    integrated, audit, matching = match_expert_labels(baseline, expert)
    expert_labels = integrated["sentiment_label_expert"]
    matched = expert_labels.isin(SENTIMENT_CLASSES)
    if not matched.any() or matched.sum() != audit["match_status"].eq("Matched").sum():
        raise ValueError("Evaluasi memerlukan pasangan label pakar unik yang berhasil dicocokkan.")

    development = development_rows(reviews, expert, expert_labels)
    if not development.any():
        raise ValueError("Tidak ada ulasan pengembangan di luar set pakar.")
    excluded_terms = CONTEXTUAL_TERMS | ACTIVE_NEGATIONS | NEGATION_MODIFIERS
    if args.filter_inset_domain:
        excluded_terms |= DOMAIN_TERMS | FUNCTION_WORDS
    inset_candidates, sources, inset_stats = read_inset_candidates(
        ((args.inset_positive, 1), (args.inset_negative, -1)), excluded_terms
    )
    frequency = document_frequencies(clauses[development], inset_candidates)
    inset = {term: weight for term, weight in inset_candidates.items() if frequency[term]}
    oov = {}
    known = LEXICON.get_combined_lexicons()
    for term, count in frequency.items():
        if count >= args.min_oov_docs and term not in known:
            _, weight, _ = classify_candidate(term)
            if weight:
                oov[term] = weight

    combined = oov | inset
    modes = {"baseline": {}, "inset": inset, "oov": oov, "inset_oov": combined}
    outputs = reviews.copy()
    rows = []
    details = {}
    for mode, entries in modes.items():
        predictions = baseline if mode == "baseline" else label_dataframe(reviews, scorer=LEXICON.with_expansion(entries))
        for column in ("sentiment_label", "sentiment_score", "sentiment_normalized"):
            outputs[f"{mode}_{column}"] = predictions[column]
        metrics, details[mode] = evaluate_mode(predictions, baseline["sentiment_label"], expert_labels)
        rows.append({"mode": mode, "entri_tambahan": len(entries), **metrics})

    summary = pd.DataFrame(rows)
    overlap = inset.keys() & oov.keys()
    candidate_columns = ["kata", "jumlah_ulasan_pengembangan", "bobot_inset", "bobot_oov", "bobot_gabungan", "sumber_kata_inset"]
    candidates = pd.DataFrame([
        (term, frequency[term], inset.get(term), oov.get(term), combined[term], " | ".join(sorted(sources.get(term, ()))))
        for term in sorted(combined, key=lambda term: (-frequency[term], term))
    ], columns=candidate_columns)
    comparison = summarize_comparison(rows, expert_labels[matched].value_counts(), args.export_mode)
    report = {
        "preprocessing_version": PREPROCESSING_VERSION,
        "threshold": NEUTRAL_THRESHOLD,
        "urutan_kelas": SENTIMENT_CLASSES,
        "jumlah_ulasan": len(reviews),
        "periode_ulasan": [reviews["tanggal"].min(), reviews["tanggal"].max()] if "tanggal" in reviews else None,
        "jumlah_ulasan_pakar_cocok": int(matched.sum()),
        "jumlah_ulasan_pengembangan": int(development.sum()),
        "jumlah_ulasan_terkait_pakar_dikecualikan": int((~development & ~matched).sum()),
        "minimum_ulasan_oov": args.min_oov_docs,
        "sumber_inset": INSET_REPO,
        "filter_inset_domain": args.filter_inset_domain,
        "prioritas_ekspansi_gabungan": "InSet untuk istilah yang muncul di kedua daftar kandidat.",
        "istilah_dikecualikan_dari_inset": sorted(excluded_terms),
        "inset_audit": dict(inset_stats),
        "entri_inset_aktif": len(inset),
        "entri_oov_aktif": len(oov),
        "entri_kedua_sumber": len(overlap),
        "konflik_kedua_sumber": sorted(term for term in overlap if inset[term] * oov[term] < 0),
        "pencocokan_pakar": matching,
        "berkas_input": {name: file_identity(path) for name, path in {
            "dataset": args.input, "pakar": args.expert,
            "baseline_positif": POSITIVE_LEXICON_PATH, "baseline_negatif": NEGATIVE_LEXICON_PATH,
            "inset_positif": args.inset_positive, "inset_negatif": args.inset_negative,
        }.items()},
        "ringkasan": rows,
        "ringkasan_hasil": comparison,
        "evaluasi_per_mode": details,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "ringkasan_eksperimen": summary,
        "hasil_label_semua_mode": outputs,
        "prediksi_validasi_pakar": outputs.loc[matched].assign(sentiment_label_expert=expert_labels[matched]),
        "audit_pencocokan_pakar": audit,
        "kandidat_ekspansi": candidates,
    }
    for filename, table in tables.items():
        table.to_csv(args.output_dir / f"{filename}.csv", index=False, encoding="utf-8-sig")
    export_path = None
    if args.export_mode:
        prefix = f"{args.export_mode}_"
        columns = [column for column in outputs if column.startswith(prefix + "sentiment_")]
        export = reviews.join(outputs[columns].rename(columns=lambda name: name.removeprefix(prefix)))
        export_path = (args.output_dir / f"stage3_labeled_{args.export_mode}.csv").resolve()
        export.to_csv(export_path, index=False, encoding="utf-8-sig")
        report["ekspor_stage3"] = str(export_path)
    (args.output_dir / "laporan_eksperimen.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary_path = args.output_dir / "ringkasan_hasil_labeling.txt"
    summary_text = render_comparison(rows, comparison, export_path)
    summary_path.write_text(summary_text + "\n", encoding="utf-8")
    print(f"\nUJI COBA LABELING | {len(reviews):,} ULASAN | THRESHOLD {NEUTRAL_THRESHOLD}")
    print(f"Ulasan pakar cocok: {matched.sum():,} | Ulasan pengembangan: {development.sum():,}")
    print(summary.to_string(index=False, float_format="{:.4f}".format))
    print(f"\n{summary_text}\n\nFile ringkasan: {summary_path.resolve()}")
    print(f"\nHasil: {args.output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--expert", type=Path, default=DEFAULT_EXPERT)
    parser.add_argument("--inset-positive", type=Path, default=INSET_DIR / "inset_positive.tsv")
    parser.add_argument("--inset-negative", type=Path, default=INSET_DIR / "inset_negative.tsv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-oov-docs", type=int, default=MIN_CANDIDATE_FREQUENCY)
    parser.add_argument("--filter-inset-domain", action="store_true", help="Saring istilah domain dan kata fungsi umum dari kandidat InSet.")
    parser.add_argument("--export-mode", choices=("baseline", "inset", "oov", "inset_oov"), help="Ekspor satu mode dengan format CSV Stage 3.")
    args = parser.parse_args()
    if args.min_oov_docs < 1:
        parser.error("--min-oov-docs harus minimal 1")
    run(args)


if __name__ == "__main__":
    main()
