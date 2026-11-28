"""Audit kamus dan tujuh tahap preprocessing pada snapshot ulasan yang sama."""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

from pipeline import scraper
from shared import constants, lexicon, preprocessing
from shared.dataset_io import read_dataset
from shared.final_config import NEUTRAL_THRESHOLD


def key(term):
    return " ".join(re.split(r"[\s_]+", term.strip().casefold()))


def terms_in_corpus(rows, max_words):
    counts = Counter()
    for tokens in rows:
        words = " ".join(tokens).split()
        for start in range(len(words)):
            counts.update(" ".join(words[start:end]) for end in range(start + 1, min(len(words), start + max_words) + 1))
    return counts


def audit(input_path: Path, output_dir: Path):
    df = read_dataset(input_path).fillna("")
    raw = df["content"].tolist()
    prepared = [preprocessing.preprocess_text(text, return_steps=True) for text in raw]
    before_norm = [steps["3_tokenizing"] for _, steps in prepared]
    before_stop = [steps["5_negation"] for _, steps in prepared]
    before_stem = [steps["6_stopwords"] for _, steps in prepared]
    after_stem = [text.split() for text, _ in prepared]
    raw_counts = terms_in_corpus(before_norm, 12)
    stem_input = Counter(token for tokens in before_stem for token in tokens)
    stop_input = Counter(token for tokens in before_stop for token in tokens)
    processed_counts = terms_in_corpus(after_stem, 12)
    lex_paths = (constants.POSITIVE_LEXICON_PATH, constants.NEGATIVE_LEXICON_PATH)
    candidates = sorted((constants.BASE_DIR / "dataset").glob("kamus*.tsv"))
    combined = lexicon.LEXICON.get_combined_lexicons()
    dictionary_rows = []
    summary = []

    def add(source, pairs, observed, kind, sign=0):
        seen = Counter(key(term) for term, _ in pairs)
        status = Counter()
        reached = set()
        for term, value in pairs:
            lookup = key(term)
            issues = []
            if seen[lookup] > 1:
                issues.append("kunci_duplikat")
            if not lookup or not isinstance(value, str) or not value.strip():
                issues.append("format_entri")
            if sign:
                try:
                    weight = float(value.replace(",", "."))
                    if not math.isfinite(weight) or weight * sign <= 0:
                        issues.append("bobot_tidak_sah")
                    if term in combined and combined[term] * weight < 0:
                        issues.append("polaritas_berlawanan_dengan_aktif")
                except ValueError:
                    issues.append("bobot_tidak_sah")
            count = observed.get(lookup, 0)
            # Kata ber-underscore bisa juga menjadi token utuh hasil negasi.
            count = max(count, observed.get(term, 0))
            if count:
                reached.add(lookup)
            status.update(issues)
            stem_form = " ".join(preprocessing.STEMMER.stem(word) for word in lookup.split()) if sign else ""
            dictionary_rows.append({
                "sumber": source, "jenis": kind, "entri": term, "isi_atau_bobot": value,
                "kemunculan_unit": count, "temuan": " | ".join(issues),
                "kemunculan_sebelum_normalisasi": raw_counts.get(lookup, 0),
                "bentuk_sastrawi": stem_form,
                "kemunculan_bentuk_sastrawi": processed_counts.get(stem_form, 0) if stem_form else 0,
            })
        summary.append({"sumber": source, "jenis": kind, "baris_entri": len(pairs), "entri_unik": len(seen),
                        "entri_ditemukan": len(reached), "kunci_duplikat": sum(n > 1 for n in seen.values()),
                        "bobot_tidak_sah": status["bobot_tidak_sah"], "format_entri": status["format_entri"],
                        "polaritas_berlawanan_dengan_aktif": status["polaritas_berlawanan_dengan_aktif"]})

    for path in constants.ACTIVE_DICTIONARY_PATHS:
        pairs = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=list)
        add(path.name, [(term, val) for term, val in pairs if not term.startswith("_")], raw_counts, "normalisasi")
    for path in (*lex_paths, *candidates):
        rows = (line.strip().split("\t") for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip())
        pairs = [(row[0].strip(), row[1].strip() if len(row) >= 2 else "") for row in rows if row[0].strip().casefold() != "word"]
        sign = 1 if "posit" in path.name.lower() else -1
        add(path.name, pairs, processed_counts, "lexicon aktif" if path in lex_paths else "lexicon cadangan", sign)
    for name, words, observed in (
        ("Sastrawi kata dasar", StemmerFactory().get_words(), stem_input),
        ("Sastrawi stopword", sorted(preprocessing._STOPWORDS), stop_input),
        ("Stopword tambahan", constants.ADDITIONAL_STOPWORDS, stop_input),
        ("Stopword efektif", sorted(getattr(preprocessing, "EFFECTIVE_STOPWORDS", preprocessing.ALL_STOPWORDS - preprocessing.PROTECTED)), stop_input),
        ("Negasi aktif", sorted(constants.ACTIVE_NEGATIONS), raw_counts),
        ("Petunjuk bahasa Indonesia", sorted(scraper.INDONESIAN_HINTS), raw_counts),
        ("Petunjuk bahasa Inggris", sorted(scraper.ENGLISH_HINTS), raw_counts),
        *((f"Aspek {name}", words, raw_counts) for name, words in constants.ASPECT_KEYWORDS.items()),
    ):
        add(name, [(word, word) for word in words], observed, "daftar kata")

    candidates_to_label = []
    hit_count = sum_tokens = 0
    oov = Counter()
    for pos, ((text, steps), tokens) in enumerate(zip(prepared, after_stem)):
        if hasattr(lexicon.LEXICON, "match_tokens"):
            groups = steps.get("7_stemming_clauses", [tokens])
            matches = [match for group in groups for match in lexicon.LEXICON.match_tokens(group)]
            scores = [weight for _, weight in matches]
            hits = sum(len(span) for span, weight in matches if weight)
            oov.update(token for span, weight in matches if not weight for token in span)
        else:
            scores = [lexicon.LEXICON.classify_token(token) for token in tokens]
            hits = sum(bool(score) for score in scores)
            oov.update(token for token, score in zip(tokens, scores) if not score)
        hit_count += hits
        sum_tokens += len(tokens)
        if tokens and not hits:
            reason = "tanpa_bobot"
        elif hits and math.isclose(sum(scores), 0, abs_tol=1e-9):
            reason = "bobot_saling_meniadakan"
        else:
            continue
        candidates_to_label.append({"reviewId": df.iloc[pos].get("reviewId", ""), "content": raw[pos],
                                    "processed_text": text, "alasan": reason, "label_pakar": ""})

    examples = ["Aplikasi ini BAGUS!!! Tapi gak bisa digunakan 🙂", "Aplikasi ini sangat bagus",
                "belum stabil", "tidak terlalu bagus", "gak bisa login", "tolong perbaiki iklannya",
                "soalnya menarik, tapi aplikasinya sering crash", "tidak. bagus", "bukan cuma bagus"]
    traces = []
    for original in examples:
        text, steps = preprocessing.preprocess_text(original, return_steps=True)
        sentiment = lexicon.classify_sentiment(text, threshold=NEUTRAL_THRESHOLD,
                                               clauses=steps["7_stemming_clauses"])
        traces.append({"content": original, **steps, "processed_text": text, **sentiment})
    output_dir.mkdir(parents=True, exist_ok=True)
    for file, rows in (("audit_kamus.csv", dictionary_rows), ("ringkasan_kamus.csv", summary),
                       ("kandidat_anotasi.csv", candidates_to_label)):
        pd.DataFrame(rows).to_csv(output_dir / file, sep=";", encoding="utf-8-sig", index=False)
    result = {"ulasan": len(raw), "token": sum_tokens, "token_cocok_lexicon": hit_count,
              "cakupan_token_persen": round(100 * hit_count / sum_tokens, 2) if sum_tokens else 0,
              "kandidat": dict(Counter(row["alasan"] for row in candidates_to_label)), "oov_terbanyak": oov.most_common(25),
              "contoh_per_tahap": traces}
    (output_dir / "audit_preprocessing.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    audit(args.input, args.output_dir)
