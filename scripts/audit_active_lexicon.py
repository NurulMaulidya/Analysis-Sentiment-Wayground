"""Audit perubahan kamus aktif dengan snapshot sebelum kurasi dan data Wayground."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from pipeline.integrate_expert_labels import match_expert_labels, read_table
from pipeline.labeling import label_dataframe
from scripts.experiments.experiment_labeling_expansion import (
    DEFAULT_EXPERT,
    DEFAULT_INPUT,
    development_rows,
    evaluate_mode,
    file_identity,
    read_reviews,
)
from shared.constants import (
    BASE_DIR,
    NEGATIVE_LEXICON_PATH,
    POSITIVE_LEXICON_PATH,
    PREPROCESSING_VERSION,
    SENTIMENT_CLASSES,
)
from shared.final_config import NEUTRAL_THRESHOLD
from shared.lexicon import TwoLexicon, _read_lexicon_file, classify_sentiment
from shared.preprocessing import preprocess_text

FILES = (POSITIVE_LEXICON_PATH.name, NEGATIVE_LEXICON_PATH.name)
REFERENCE_FILES = (("kamus_positif.tsv", "kamus_negatif.tsv"), ("kamus_positive.tsv", "kamus_negative.tsv"))
CONTEXT_TERMS = set("""
    anak aplikasi app game quizizz wayground soal tugas guru siswa murid sekolah kelas kuis quiz
    ujian nilai poin fitur latih ajar didik asah tantang masuk keluar login loading pakai main proses
    muat sering lama biasa lebih sekali banget bisa guna buat terima kasih kadang sama harus paling
    tolong mohon salah iklan parah pencet captcha akun sistem kode wifi langganan
""".split())
EXCLUSION_REASONS = {
    "dikeluarkan_kontekstual": "Kata tunggal memerlukan frasa atau konteks untuk menunjukkan sentimen.",
    "dikeluarkan_dari_kurasi": "Teramati dalam korpus, tetapi tidak terpilih dalam daftar terkurasi dan seimbang.",
    "dikeluarkan_tanpa_kemunculan": "Entri dan bentuk preprocessing-nya tidak ditemukan dalam korpus pengembangan.",
}


def load_scorer(directory: Path) -> TwoLexicon:
    positive, negative = [directory / name for name in FILES]
    return TwoLexicon(positive_path=positive, negative_path=negative)


def collect_evidence(reviews, clauses, target_terms):
    """Hitung jumlah dokumen dan simpan contoh ID dalam klausa yang sama."""
    counts = Counter()
    examples = defaultdict(list)
    max_words = max(map(lambda term: len(term.split()), target_terms))
    for review_id, groups in zip(reviews["reviewId"], clauses):
        matches = set()
        for tokens in groups:
            for start in range(len(tokens)):
                for end in range(start + 1, min(start + max_words, len(tokens)) + 1):
                    term = " ".join(tokens[start:end])
                    if term in target_terms:
                        matches.add(term)
        counts.update(matches)
        for term in matches:
            if review_id and len(examples[term]) < 3:
                examples[term].append(review_id)
    return counts, examples


def audit_rows(before, after, reference_weights, normalization, counts, examples, decisions):
    normalized_weights = defaultdict(set)
    for key, value in before.items():
        if normalization[key]:
            normalized_weights[normalization[key]].add(value)
    rows = []
    for key in sorted(before.keys() | after.keys()):
        old = before.get(key)
        current = after.get(key)
        canonical = normalization[key]
        mapped = after.get(canonical) if canonical != key else None
        if old is None:
            action = "ditambahkan"
        elif current is not None:
            if old * current < 0:
                action = "polaritas_dikoreksi"
            elif old != current:
                action = "bobot_dikoreksi"
            else:
                action = "dipertahankan"
        elif key in CONTEXT_TERMS or (canonical in CONTEXT_TERMS and mapped is None):
            action = "dikeluarkan_kontekstual"
        elif mapped is not None:
            action = "dialihkan_ke_bentuk_preprocessing"
        elif counts[key] or counts[canonical]:
            action = "dikeluarkan_dari_kurasi"
        else:
            action = "dikeluarkan_tanpa_kemunculan"
        weights = normalized_weights[canonical]
        rows.append({
            "entri": key,
            "bobot_lama": old,
            "bobot_baru": current,
            "hasil_preprocessing_entri": canonical,
            "bobot_baru_bentuk_preprocessing": mapped,
            "dokumen_pengembangan_entri": counts[key],
            "dokumen_pengembangan_bentuk_preprocessing": counts[canonical],
            "contoh_reviewId_entri": " | ".join(examples[key]),
            "contoh_reviewId_bentuk_preprocessing": " | ".join(examples[canonical]),
            "bobot_referensi_positif_negatif": reference_weights[0].get(key),
            "bobot_referensi_positive_negative": reference_weights[1].get(key),
            "konflik_polaritas_setelah_normalisasi_lama": bool(weights and min(weights) < 0 < max(weights)),
            "keputusan": action,
            "alasan_kurasi": EXCLUSION_REASONS.get(action, decisions.get(key if current is not None else canonical, "")),
        })
    return pd.DataFrame(rows)


def coverage(clauses, scorer):
    reviews = tokens = 0
    for groups in clauses:
        count = sum(len(span) for group in groups for span, weight in scorer.match_tokens(group) if weight)
        tokens += count
        reviews += bool(count)
    return {"ulasan_dengan_bobot": reviews, "token_berbobot": tokens}


def run(args):
    original = load_scorer(args.baseline_dir)
    candidate = load_scorer(args.candidate_dir)
    before = original.get_combined_lexicons()
    after = candidate.get_combined_lexicons()
    if len(candidate.positive_lexicon) != len(candidate.negative_lexicon):
        raise ValueError("Jumlah kamus positif dan negatif harus sama.")
    if context := after.keys() & CONTEXT_TERMS:
        raise ValueError(f"Kata kontekstual masih berbobot: {sorted(context)}")
    curated = pd.read_csv(args.decisions, sep="\t", encoding="utf-8-sig")
    if curated["entri"].duplicated().any() or curated.set_index("entri")["bobot"].to_dict() != after:
        raise ValueError("Isi keputusan kurasi berbeda dengan kamus yang diuji.")
    decisions = curated.set_index("entri")["alasan_polaritas"].to_dict()

    reviews, clauses = read_reviews(args.input)
    baseline_labels = label_dataframe(reviews, scorer=original)
    expert, _ = read_table(args.expert)
    joined, matches, matching = match_expert_labels(baseline_labels, expert)
    expert_labels = joined["sentiment_label_expert"]
    matched = expert_labels.isin(SENTIMENT_CLASSES)
    if not matched.any() or matched.sum() != matches["match_status"].eq("Matched").sum():
        raise ValueError("Evaluasi memerlukan ulasan pakar yang cocok secara unik.")
    development = development_rows(reviews, expert, expert_labels)

    normalization = {}
    for term in before.keys() | after.keys():
        text, steps = preprocess_text(term, return_steps=True)
        normalization[term] = text if len(steps["7_stemming_clauses"]) == 1 else ""
    targets = (before.keys() | after.keys() | set(normalization.values())) - {""}
    counts, examples = collect_evidence(reviews.loc[development], clauses[development], targets)
    processed_signs = defaultdict(set)
    for term, weight in after.items():
        if sum(score for _, score in candidate.match_tokens(term.split())) != weight:
            raise ValueError(f"Entri aktif tidak menghasilkan bobot yang ditetapkan: {term}")
        prepared = preprocess_text(term.replace("_", " "))
        if not counts[term] and prepared != term:
            raise ValueError(f"Entri belum didukung bentuk preprocessing: {term}")
        if prepared:
            processed_signs[prepared].add(weight > 0)
    if conflicts := sorted(term for term, signs in processed_signs.items() if len(signs) > 1):
        raise ValueError(f"Konflik polaritas setelah preprocessing: {conflicts}")

    reference_weights = [
        _read_lexicon_file(BASE_DIR / "dataset" / positive, "positive")
        | _read_lexicon_file(BASE_DIR / "dataset" / negative, "negative")
        for positive, negative in REFERENCE_FILES
    ]
    audit = audit_rows(before, after, reference_weights, normalization, counts, examples, decisions)
    assert audit["bobot_lama"].notna().sum() == len(before)
    result = label_dataframe(reviews, scorer=candidate)
    metrics = {}
    details = {}
    for name, scorer, predictions in (("aktif_lama", original, baseline_labels), ("aktif_kurasi", candidate, result)):
        metrics[name], details[name] = evaluate_mode(predictions, baseline_labels["sentiment_label"], expert_labels)
        metrics[name].update(coverage(clauses, scorer))

    examples_to_score = (
        "aplikasi ini digunakan di kelas", "siswa masuk dengan kode", "tolong jawab",
        "tidak terlalu bagus", "gak bisa login", "tolong perbaiki iklannya",
        "soalnya menarik, tapi aplikasinya sering crash", "aplikasinya tidak ada iklan", "seru parah",
    )
    probes = []
    for raw in examples_to_score:
        text, steps = preprocess_text(raw, return_steps=True)
        row = {"teks_asli": raw, "processed_text": text}
        for name, scorer in (("aktif_lama", original), ("aktif_kurasi", candidate)):
            row[name] = classify_sentiment(text, NEUTRAL_THRESHOLD, clauses=steps["7_stemming_clauses"], scorer=scorer)
        probes.append(row)

    summary = {
        "preprocessing_version": PREPROCESSING_VERSION,
        "threshold": NEUTRAL_THRESHOLD,
        "urutan_kelas": SENTIMENT_CLASSES,
        "baris_dataset": len(reviews),
        "baris_pengembangan": int(development.sum()),
        "baris_pakar_cocok": int(matched.sum()),
        "pencocokan_pakar": matching["matching"],
        "entri_sebelum": {"positif": len(original.positive_lexicon), "negatif": len(original.negative_lexicon)},
        "entri_sesudah": {"positif": len(candidate.positive_lexicon), "negatif": len(candidate.negative_lexicon)},
        "konflik_polaritas_kamus_aktif": len(conflicts),
        "keputusan": {key: int(value) for key, value in audit["keputusan"].value_counts().items()},
        "entri_aktif_terlihat_di_pengembangan": sum(bool(counts[term]) for term in after),
        "entri_aktif_dengan_ujicoba_preprocessing_saja": sum(not counts[term] for term in after),
        "metrik": metrics,
        "per_kelas": details,
        "contoh": probes,
        "checksum_input": {name: file_identity(path) for name, path in (
            ("dataset", args.input), ("pakar", args.expert), ("keputusan_kurasi", args.decisions),
            *((f"lama_{name}", args.baseline_dir / name) for name in FILES),
            *((f"kurasi_{name}", args.candidate_dir / name) for name in FILES),
        )},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(args.output_dir / "audit_per_entri.tsv", sep="\t", encoding="utf-8-sig", index=False)
    result.to_csv(args.output_dir / "stage3_labeled_kurasi.csv", encoding="utf-8-sig", index=False)
    pd.DataFrame.from_dict(metrics, orient="index").rename_axis("mode").to_csv(
        args.output_dir / "metrik_perbandingan.csv", encoding="utf-8-sig"
    )
    report = args.output_dir / "ringkasan_audit.json"
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Diaudit: {len(before):,} entri lama. Kamus aktif hasil kurasi: {len(after):,} entri.")
    print(pd.DataFrame.from_dict(metrics, orient="index").to_string())
    print(f"Laporan: {report.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, default=POSITIVE_LEXICON_PATH.parent)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--expert", type=Path, default=DEFAULT_EXPERT)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args())
