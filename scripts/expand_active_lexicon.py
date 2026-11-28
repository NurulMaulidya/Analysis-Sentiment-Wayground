"""Susun perluasan kamus yang seimbang dari daftar usulan berpolaritas."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import pandas as pd

from pipeline.integrate_expert_labels import match_expert_labels, read_table
from pipeline.labeling import label_dataframe
from scripts.audit_active_lexicon import CONTEXT_TERMS, FILES, collect_evidence, load_scorer
from scripts.experiments.experiment_labeling_expansion import DEFAULT_EXPERT, DEFAULT_INPUT, development_rows, read_reviews
from shared.preprocessing import NEGATION_IDIOMS, preprocess_text

CONTEXT_WORDS = CONTEXT_TERMS | set("""
    aksi amat arti atur babak bayar belur bentuk biaya bur cerah cinta desain diri fungsi gaya gemas
    harga hasil hemat hitung ilmu ingat inspirasi jaring jenis kerja kocak kualitas kuat lancarannya
    langgar laku latih legal mahal masalah materi media minat mode minta motivasi murah orisinal
    pembiayaan pikir proses rasa ruang segar sesuai sifat sisa standar untung valid waktu yakin
""".split())
# Kata penentu seperti "berhasil" atau "dua" dapat hilang saat preprocessing.
AMBIGUOUS_PHRASES = {
    "akses buka", "akses batas terus", "hasil buka", "hasil simpan", "hasil unduh", "hasil unggah",
    "login hasil", "login ulang", "materi kualitas", "soal kualitas", "soal variasi", "tagih kali",
}


def run(args):
    baseline = load_scorer(args.baseline_dir)
    previous = baseline.get_combined_lexicons()
    curated = pd.read_csv(args.baseline_dir / "kurasi.tsv", sep="\t", encoding="utf-8-sig")
    if curated["entri"].duplicated().any() or curated.set_index("entri")["bobot"].to_dict() != previous:
        raise ValueError("File kurasi belum sesuai dengan kamus awal.")
    notes = curated.set_index("entri")["alasan_polaritas"].to_dict()
    reviews, clauses = read_reviews(args.input)
    expert, _ = read_table(args.expert)
    joined, _, _ = match_expert_labels(label_dataframe(reviews, scorer=baseline), expert)
    development = development_rows(reviews, expert, joined["sentiment_label_expert"])
    if not development.any():
        raise ValueError("Korpus pengembangan kosong.")

    inputs = pd.read_csv(args.seed, sep="\t", encoding="utf-8-sig", keep_default_na=False)
    records = []
    for raw, minimum, purpose in inputs.itertuples(index=False, name=None):
        if not math.isfinite(minimum) or minimum == 0 or not purpose:
            raise ValueError(f"Usulan tidak memiliki bobot dan alasan yang sah: {raw}")
        term, steps = preprocess_text(raw, return_steps=True)
        records.append({
            "teks_asli": raw,
            "entri": term if len(steps["7_stemming_clauses"]) == 1 else "",
            "bobot_minimum": minimum,
            "alasan_polaritas": purpose,
        })

    frequencies, _ = collect_evidence(reviews[development], clauses[development], {r["entri"] for r in records if r["entri"]})
    signs = defaultdict(set)
    for row in records:
        signs[row["entri"]].add(row["bobot_minimum"] > 0)
    canonical_previous = {
        preprocess_text(key.replace("_", " ")): weight for key, weight in previous.items()
    }
    candidates = {}
    for row in records:
        raw, term, minimum = row["teks_asli"], row["entri"], row["bobot_minimum"]
        row["jumlah_ulasan_pengembangan"] = frequencies[term]
        if not term or (" " in raw and " " not in term and "_" not in term):
            row["keputusan"] = "frasa_hilang_atau_lintas_klausa"
        elif term in CONTEXT_WORDS or term in AMBIGUOUS_PHRASES:
            row["keputusan"] = "istilah_kontekstual"
        elif any(tuple(token.split("_")[:2]) in NEGATION_IDIOMS for token in term.split()) and " " not in term:
            row["keputusan"] = "idiom_negasi_tanpa_polaritas"
        elif term in previous:
            row["keputusan"] = "entri_kamus_awal"
        elif len(signs[term]) > 1 or canonical_previous.get(term, minimum) * minimum < 0:
            row["keputusan"] = "konflik_polaritas"
        elif not frequencies[term] and preprocess_text(term.replace("_", " ")) != term:
            row["keputusan"] = "bentuk_belum_terverifikasi"
        elif term in candidates:
            row["keputusan"] = "varian_entri_yang_sama"
        else:
            candidates[term] = row
            row["keputusan"] = "di_luar_jumlah_target"

    weights = previous.copy()
    for sign in (1, -1):
        remaining = args.target - sum(score * sign > 0 for score in previous.values())
        if remaining < 0:
            raise ValueError("Target lebih kecil dari jumlah entri kamus awal.")
        eligible = [row for row in candidates.values() if row["bobot_minimum"] * sign > 0]
        eligible.sort(key=lambda row: -row["jumlah_ulasan_pengembangan"])
        if len(eligible) < remaining:
            raise ValueError(f"Polaritas {sign:+}: hanya {len(eligible)} usulan untuk {remaining} entri tambahan.")
        for row in eligible[:remaining]:
            term = row["entri"]
            old_score = sum(weight for _, weight in baseline.match_tokens(term.split()))
            weights[term] = sign * max(abs(row["bobot_minimum"]), sign * old_score)
            notes[term] = row["alasan_polaritas"]
            row["keputusan"] = "ditambahkan"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, sign in zip(FILES, (1, -1)):
        with (args.output_dir / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(("word", "weight"))
            writer.writerows((term, f"{weight:g}") for term, weight in sorted(weights.items()) if weight * sign > 0)
    pd.DataFrame((term, weight, notes[term]) for term, weight in sorted(weights.items())).to_csv(
        args.output_dir / "kurasi.tsv", sep="\t", header=["entri", "bobot", "alasan_polaritas"],
        index=False, encoding="utf-8-sig",
    )
    pd.DataFrame(records).to_csv(args.output_dir / "audit_usulan.tsv", sep="\t", index=False, encoding="utf-8-sig")
    print(f"Kandidat tersusun: {args.target} entri per polaritas. Korpus pengembangan: {development.sum()} ulasan.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--expert", type=Path, default=DEFAULT_EXPERT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target", type=int, default=500)
    run(parser.parse_args())
