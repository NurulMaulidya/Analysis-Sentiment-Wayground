"""
AUDIT OOV - WAYGROUND SENTIMENT ANALYSIS
========================================

Audit vocabulary terhadap dataset preprocessing.

Prinsip:
- Hanya membaca positive.tsv dan negative.tsv.
- Tidak ada hard-coded OOV aktif.
- Tidak ada auto-expansion.
- Tidak mengubah lexicon.
- Tidak mengubah dataset canonical.
- OOV yang ditemukan hanya menjadi bahan audit/manual validation.
- Loader TSV dan CSV dibuat toleran terhadap BOM, delimiter campuran,
  dan baris rusak. Baris CSV bermasalah diperbaiki bila memungkinkan.
"""

from pathlib import Path
from collections import Counter, defaultdict
import json
import sys
import csv

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT / "data" / "pipeline_output" / "stage2_preprocessed_new.csv"
)

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.constants import NEGATIVE_LEXICON_PATH as NEGATIVE_LEXICON
from shared.constants import POSITIVE_LEXICON_PATH as POSITIVE_LEXICON
from shared.lexicon import LEXICON, get_oov_tokens

OUTPUT_DIR = PROJECT_ROOT / "output" / "lexicon_audit"

OUTPUT_XLSX = OUTPUT_DIR / "audit_oov_stage2.xlsx"
OUTPUT_TSV = OUTPUT_DIR / "oov_kandidat_sentimen.tsv"
OUTPUT_JSON = OUTPUT_DIR / "audit_oov_report.json"

TEXT_COLUMN = "processed_text"
MIN_CANDIDATE_FREQUENCY = 5
MAX_EXAMPLES = 5


FUNCTION_WORDS = {
    "dan", "atau", "yang", "untuk", "dengan", "dari", "ke", "di",
    "pada", "dalam", "ini", "itu", "saya", "aku", "kami", "kita",
    "mereka", "dia", "nya", "jadi", "agar", "karena", "kalau",
    "jika", "sangat", "lebih", "masih", "sudah", "telah", "akan",
    "bisa", "mau", "ingin", "terus", "juga", "cuma", "hanya",
    "buat", "dapat", "ada", "tidak", "saja", "seperti",
}

POSITIVE_HINTS = {
    "bagus", "baik", "seru", "suka", "senang", "mudah", "bantu",
    "membantu", "cocok", "mantap", "keren", "puas", "sukses",
    "nyaman", "hebat", "sempurna", "menarik", "asyik", "terbaik",
    "love", "seneng",
}

NEGATIVE_HINTS = {
    "buruk", "jelek", "error", "lambat", "lemot", "ngeleg",
    "ngelag", "lag", "crash", "gagal", "susah", "sulit", "kecewa",
    "rusak", "bug", "parah", "ganggu", "mengganggu", "bosan",
    "forceclose", "keluar", "macet", "hang", "down",
}


def classify_candidate(word: str):
    word = word.lower().strip()

    if word in POSITIVE_HINTS:
        return (
            "Positif",
            2.0,
            "Kandidat positif berdasarkan screening awal",
        )

    if word in NEGATIVE_HINTS:
        return (
            "Negatif",
            -2.0,
            "Kandidat negatif berdasarkan screening awal",
        )

    if word in FUNCTION_WORDS:
        return (
            "Bukan sentimen",
            0.0,
            "Kata fungsi/kontekstual umum",
        )

    return (
        "Review manual",
        0.0,
        "Belum dapat ditentukan secara heuristik",
    )



def detect_delimiter(path: Path) -> str:
    """Detect delimiter from a small sample without assuming comma."""
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(12000)

    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\\t|")
        return dialect.delimiter
    except csv.Error:
        first_nonempty = next(
            (line for line in sample.splitlines() if line.strip()), ""
        )
        counts = {d: first_nonempty.count(d) for d in [",", ";", "\\t", "|"]}
        return max(counts, key=counts.get)


def load_dataset_robust(path: Path) -> pd.DataFrame:
    """
    Load dataset safely for audit purposes.

    First tries the normal C parser. If the CSV is malformed, falls back to
    the Python parser with a bad-line repair callback. The repair preserves
    malformed rows instead of silently dropping them.
    """
    delimiter = detect_delimiter(path)

    try:
        return pd.read_csv(
            path,
            sep=delimiter,
            encoding="utf-8-sig",
            engine="c",
        )
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        print(f"[DATA] Parser standar gagal: {exc}")
        print(f"[DATA] Fallback parser Python, delimiter={delimiter!r}")

    # Read header first so the repair callback knows the expected width.
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, delimiter=delimiter)
        header = next(reader)

    expected = len(header)
    text_idx = header.index(TEXT_COLUMN) if TEXT_COLUMN in header else None

    repaired = 0
    skipped = 0

    def repair_bad_line(fields):
        nonlocal repaired, skipped

        if len(fields) == expected:
            return fields

        if len(fields) < expected:
            skipped += 1
            return None

        # Extra delimiters usually originate from unquoted text.
        # If processed_text is present, preserve all excess pieces in that
        # column because OOV auditing only depends on the processed text.
        if text_idx is not None:
            extra = len(fields) - expected
            if text_idx + extra < len(fields):
                merged = fields[:text_idx]
                merged.append(delimiter.join(fields[text_idx:text_idx + extra + 1]))
                merged.extend(fields[text_idx + extra + 1:])
                if len(merged) == expected:
                    repaired += 1
                    return merged

        # Conservative fallback: merge surplus fields into the final column.
        repaired += 1
        return fields[:expected - 1] + [delimiter.join(fields[expected - 1:])]

    df = pd.read_csv(
        path,
        sep=delimiter,
        encoding="utf-8-sig",
        engine="python",
        on_bad_lines=repair_bad_line,
    )

    print(f"[DATA] Malformed rows repaired : {repaired}")
    print(f"[DATA] Malformed rows skipped  : {skipped}")

    if df.empty:
        raise ValueError("Dataset berhasil dibaca tetapi kosong.")

    return df


def main():
    print("=" * 90)
    print("AUDIT OOV - WAYGROUND SENTIMENT ANALYSIS")
    print("MODE: TWO-LEXICON ONLY")
    print("=" * 90)

    print(f"[DATA] Dataset   : {DATA_PATH}")
    print(f"[LEXICON] Positif: {POSITIVE_LEXICON}")
    print(f"[LEXICON] Negatif: {NEGATIVE_LEXICON}")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_PATH}")

    df = load_dataset_robust(DATA_PATH)

    if TEXT_COLUMN not in df.columns:
        raise KeyError(
            f"Kolom '{TEXT_COLUMN}' tidak ditemukan. "
            f"Kolom tersedia: {list(df.columns)}"
        )

    print(f"[DATA] Rows      : {len(df)}")
    print(f"[DATA] Text col  : {TEXT_COLUMN}")

    positive = LEXICON.positive_lexicon
    negative = LEXICON.negative_lexicon
    overlap = set(positive) & set(negative)
    vocabulary = LEXICON.get_combined_lexicons()
    phrases = [term for term in vocabulary if " " in term]

    print(f"[LEXICON] Positive words : {len(positive)}")
    print(f"[LEXICON] Negative words : {len(negative)}")
    print(f"[LEXICON] Vocabulary     : {len(vocabulary)}")
    print(f"[LEXICON] Phrases        : {len(phrases)}")
    print(f"[LEXICON] Overlap        : {len(overlap)}")
    print("[LEXICON] Hard-coded OOV : DISABLED")
    print("[LEXICON] Auto-expansion  : DISABLED")

    counter = Counter()
    examples = defaultdict(list)

    clause_column = df.get("processed_clauses", pd.Series("", index=df.index))
    for text, stored_clauses in zip(df[TEXT_COLUMN].fillna("").astype(str), clause_column):
        if not text.strip():
            continue

        clauses = json.loads(stored_clauses) if isinstance(stored_clauses, str) and stored_clauses else [text.split()]
        oov_words = [word for group in clauses for word in get_oov_tokens(group)]

        counter.update(oov_words)

        for word in set(oov_words):
            if len(examples[word]) < MAX_EXAMPLES:
                examples[word].append(text)

    total_oov_occurrences = sum(counter.values())
    unique_oov = len(counter)

    print()
    print("[OOV] Unique OOV       :", unique_oov)
    print("[OOV] Total occurrences:", total_oov_occurrences)

    rows = []

    for rank, (word, frequency) in enumerate(
        counter.most_common(),
        start=1,
    ):
        candidate, suggested_score, reason = classify_candidate(word)

        rows.append({
            "rank": rank,
            "word": word,
            "frequency": int(frequency),
            "percentage": (
                round(
                    100 * frequency / total_oov_occurrences,
                    4,
                )
                if total_oov_occurrences
                else 0
            ),
            "candidate_sentiment": candidate,
            "suggested_score": suggested_score,
            "example_reviews": " || ".join(
                examples.get(word, [])
            ),
            "decision": "",
            "reason": reason,
        })

    all_oov_df = pd.DataFrame(rows)

    if all_oov_df.empty:
        all_oov_df = pd.DataFrame(
            columns=[
                "rank", "word", "frequency", "percentage",
                "candidate_sentiment", "suggested_score",
                "example_reviews", "decision", "reason",
            ]
        )

    candidate_df = all_oov_df[
        all_oov_df["frequency"] >= MIN_CANDIDATE_FREQUENCY
    ].copy()

    sentiment_candidate_df = candidate_df[
        candidate_df["candidate_sentiment"].isin(
            ["Positif", "Negatif"]
        )
    ].copy()

    summary = pd.DataFrame([
        ["Dataset", str(DATA_PATH)],
        ["Jumlah review", len(df)],
        ["Positive lexicon", len(positive)],
        ["Negative lexicon", len(negative)],
        ["Total vocabulary", len(vocabulary)],
        ["Phrase lexicon", len(phrases)],
        ["Cross-polarity conflict", len(overlap)],
        ["Hard-coded OOV", False],
        ["Auto expansion", False],
        ["Unique OOV", unique_oov],
        ["Total OOV occurrences", total_oov_occurrences],
        ["OOV frequency >= threshold", len(candidate_df)],
        ["Kandidat positif/negatif", len(sentiment_candidate_df)],
        ["Minimum candidate frequency", MIN_CANDIDATE_FREQUENCY],
    ], columns=["metric", "value"])

    priority_df = sentiment_candidate_df[
        [
            "rank",
            "word",
            "frequency",
            "percentage",
            "candidate_sentiment",
            "suggested_score",
            "example_reviews",
            "decision",
            "reason",
        ]
    ].copy()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        summary.to_excel(
            writer,
            sheet_name="Ringkasan",
            index=False,
        )
        all_oov_df.to_excel(
            writer,
            sheet_name="Semua OOV",
            index=False,
        )
        candidate_df.to_excel(
            writer,
            sheet_name="Kandidat Prioritas",
            index=False,
        )
        priority_df.to_excel(
            writer,
            sheet_name="Kandidat Sentimen",
            index=False,
        )

    priority_df.to_csv(
        OUTPUT_TSV,
        sep="\t",
        index=False,
        encoding="utf-8-sig",
    )

    json_report = {
        "method": {
            "mode": "TWO-LEXICON ONLY",
            "dataset": str(DATA_PATH),
            "text_column": TEXT_COLUMN,
            "positive_lexicon": str(POSITIVE_LEXICON),
            "negative_lexicon": str(NEGATIVE_LEXICON),
            "hard_coded_oov_active": False,
            "auto_expansion": False,
            "phrase_aware": True,
            "min_candidate_frequency": MIN_CANDIDATE_FREQUENCY,
        },
        "summary": {
            "dataset_rows": int(len(df)),
            "positive_lexicon": int(len(positive)),
            "negative_lexicon": int(len(negative)),
            "vocabulary": int(len(vocabulary)),
            "phrases": int(len(phrases)),
            "cross_polarity": int(len(overlap)),
            "unique_oov": int(unique_oov),
            "total_oov_occurrences": int(total_oov_occurrences),
            "candidate_priority": int(len(candidate_df)),
            "candidate_sentiment": int(len(sentiment_candidate_df)),
        },
        "outputs": {
            "excel": str(OUTPUT_XLSX),
            "tsv": str(OUTPUT_TSV),
            "json": str(OUTPUT_JSON),
        },
    }

    OUTPUT_JSON.write_text(
        json.dumps(
            json_report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 90)
    print("HASIL AUDIT OOV")
    print("=" * 90)
    print(f"Unique OOV              : {unique_oov}")
    print(f"Total OOV occurrences   : {total_oov_occurrences}")
    print(
        f"OOV >= {MIN_CANDIDATE_FREQUENCY:<2} frequency : "
        f"{len(candidate_df)}"
    )
    print(f"Kandidat sentimen       : {len(sentiment_candidate_df)}")

    print()
    print("TOP 20 OOV:")
    print("-" * 90)

    display_cols = [
        "rank",
        "word",
        "frequency",
        "candidate_sentiment",
    ]

    if not all_oov_df.empty:
        print(
            all_oov_df[display_cols]
            .head(20)
            .to_string(index=False)
        )

    print()
    print("KANDIDAT SENTIMEN:")
    print("-" * 90)

    if not sentiment_candidate_df.empty:
        print(
            sentiment_candidate_df[
                [
                    "word",
                    "frequency",
                    "candidate_sentiment",
                    "suggested_score",
                ]
            ].to_string(index=False)
        )
    else:
        print("[INFO] Tidak ada kandidat sentiment-bearing.")

    print()
    print("[SAVE] Excel :", OUTPUT_XLSX)
    print("[SAVE] TSV   :", OUTPUT_TSV)
    print("[SAVE] JSON  :", OUTPUT_JSON)
    print()
    print("=" * 90)
    print("[PASS] AUDIT OOV SELESAI")
    print("[INFO] Active vocabulary = positive TSV + negative TSV.")
    print("[INFO] Tidak ada hard-coded OOV.")
    print("[INFO] Tidak ada auto-expansion.")
    print("[INFO] Script tidak mengubah lexicon maupun dataset canonical.")
    print("=" * 90)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print()
        print("[ERROR]", exc)
        sys.exit(1)
