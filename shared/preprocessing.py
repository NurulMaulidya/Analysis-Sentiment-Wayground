"""
Preprocessing teks final (canonical).

Urutan:
1. Cleaning
2. Case folding
3. Tokenizing
4. Normalisasi slang + phrase
5. Negation handling
6. Stopword removal
7. Stemming

Modul ini adalah SATU-SATUNYA implementasi preprocessing pada project.
Training, prediksi satu ulasan, dan prediksi file WAJIB memakai modul ini
agar teks yang masuk ke model identik dengan teks yang dipakai saat training.

Catatan:
Token negasi seperti "tidak_bagus" dipertahankan sampai akhir agar
polaritas sentimen tetap dapat dipertahankan.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import List

import pandas as pd
from Sastrawi.StopWordRemover.StopWordRemoverFactory import (
    StopWordRemoverFactory,
)

# Root project:
# Sentiment Analysis Wayground/
# ├── shared/
# │   ├── preprocessing.py
# │   └── constants.py
# └── data/

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Memastikan "python shared/preprocessing.py" tetap dapat mengimpor package
# shared dari root project.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.stemmer import create_stemmer
from shared.dataset_io import detect_delimiter
from shared.selection_reports import export_selections, print_stage_summary
from shared.constants import (
    ACTIVE_DICTIONARY_PATHS,
    ACTIVE_NEGATIONS,
    LEGACY_NEGATION_WORDS,
    LEGACY_NORMALIZATION_DICT_PATH,
    LEGACY_SLANG_DICT_PATH,
    LEGACY_VERSION,
    PREPROCESSING_VERSION,
    SENTIMENT_PROTECTED_WORDS,
    SKRIPSI_V2_VERSION,
    V2_DICTIONARY_PATHS,
    get_all_stopwords,
)

# ---------------------------------------------------------------------------
# INITIALIZATION
# ---------------------------------------------------------------------------

STEMMER = create_stemmer()
_STOPWORDS = set(StopWordRemoverFactory().get_stop_words())
ALL_STOPWORDS = get_all_stopwords(_STOPWORDS)

NEGATION_WORDS = set(LEGACY_NEGATION_WORDS)
PROTECTED = set(SENTIMENT_PROTECTED_WORDS) | NEGATION_WORDS

# ---------------------------------------------------------------------------
# DICTIONARY LOADING
# ---------------------------------------------------------------------------

def _load_json(path: Path, label: str) -> dict:
    """Load kamus JSON. Kegagalan harus terlihat, bukan menjadi kamus kosong."""
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Kamus {label} tidak ditemukan: {path}\n"
            "Kamus ini wajib ada karena tahap normalisasi aktif."
        )

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(
            f"Format kamus {label} tidak valid: {path}\n"
            "Format yang diharapkan adalah object/dictionary JSON."
        )

    return {
        str(k).lower(): v
        for k, v in data.items()
        if not str(k).startswith("_")
    }

def load_slang_dict() -> dict:
    p = LEGACY_SLANG_DICT_PATH

    fixed = p.with_name("slang_dict_fixed.json")

    return _load_json(
        fixed if fixed.exists() else p,
        "slang",
    )

def load_normalization_dict() -> dict:
    p = LEGACY_NORMALIZATION_DICT_PATH

    fixed = p.with_name("normalization_dict_fixed.json")

    return _load_json(
        fixed if fixed.exists() else p,
        "normalisasi phrase",
    )

SLANG_DICT = load_slang_dict()
NORMALIZATION_DICT = load_normalization_dict()

# Panjang maksimum phrase berdasarkan jumlah token dalam key.
MAX_PHRASE_TOKENS = max(
    (
        key.count("_") + 1
        for key in NORMALIZATION_DICT
        if "_" in key
    ),
    default=1,
)

CONTRAST_WORDS = frozenset({"tapi", "tetapi", "namun", "melainkan", "sedangkan", "padahal"})
NEGATION_MODIFIERS = frozenset({"terlalu", "sangat", "begitu", "cukup", "begini", "pernah"})
NEGATION_IDIOMS = {("bukan", "cuma"), ("bukan", "hanya"), ("tidak", "hanya"), ("kurang", "lebih")}
NEGATION_TARGET_PHRASES_V2 = {("masuk", "akal"), ("ada", "masalah")}
NEGATION_TARGET_PHRASES = NEGATION_TARGET_PHRASES_V2 | {
    ("dapat", "terhubung"), ("ramah", "pengguna"), ("user", "friendly"),
}
PRESERVED_STEMS = {"menarik", "perbaiki", "memperbaiki", "diperbaiki", "mempermudah"}
CONTEXT_PRESERVED_STEMS = PRESERVED_STEMS | {"berguna", "lemot", "perbaikan", "tersimpan"}
EFFECTIVE_STOPWORDS = (ALL_STOPWORDS | CONTRAST_WORDS | {"sangat"}) - (
    (PROTECTED - {"sangat", "napa", "nd", "engap", "stop"}) | ACTIVE_NEGATIONS
    | {"lama", "sendiri", "terus", "saja", "cuma", "hanya", "bisa", "ada", "ingin", "layak"}
)
_URL = re.compile(r"https?://[^\s<>]+|www\.[^\s<>]+", re.IGNORECASE)
_CLAUSE_BREAK = re.compile(r"[.!?,;:\r\n]+")


def _read_versioned_rules(paths):
    rules = {}
    for path in paths:
        with path.open(encoding="utf-8") as source:
            pairs = json.load(source, object_pairs_hook=list)
        for term, value in pairs:
            term_key = tuple(term.casefold().replace("_", " ").replace("-", " ").split())
            if not term_key or not isinstance(value, str) or not value.strip():
                raise ValueError(f"Aturan normalisasi kosong atau salah format: {path.name} {term!r}")
            if term_key in rules:
                raise ValueError(f"Aturan normalisasi duplikat: {path.name} {term!r}")
            rules[term_key] = tuple(value.casefold().split())
    return rules


_V2_RULES = _read_versioned_rules(V2_DICTIONARY_PATHS)
_V3_RULES = _read_versioned_rules(ACTIVE_DICTIONARY_PATHS)
_NORMALIZATION_PROFILES = {
    version: (rules, max(map(len, rules)))
    for version, rules in {SKRIPSI_V2_VERSION: _V2_RULES, PREPROCESSING_VERSION: _V3_RULES}.items()
}

# ---------------------------------------------------------------------------
# PREPROCESSING STAGES
# ---------------------------------------------------------------------------

def _legacy_clean_text(text: str) -> str:
    """
    Tahap 1 - Cleaning.
    Menghapus:
    - URL
    - emoji
    - angka
    - tanda baca/simbol
    - whitespace berlebih
    """
    if text is None:
        return ""

    text = str(text)

    # URL
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    # Emoji / karakter Unicode supplementary
    text = re.sub(
        r"[\U00010000-\U0010FFFF]",
        " ",
        text,
    )

    # Angka
    text = re.sub(r"\d+", " ", text)

    # Tanda baca dan simbol.
    # \w dipertahankan agar huruf, angka, dan underscore tetap tersedia.
    text = re.sub(
        r"[^\w\s]",
        " ",
        text,
        flags=re.UNICODE,
    )

    return re.sub(r"\s+", " ", text).strip()

def case_fold(text: str) -> str:
    """Tahap 2 - Case folding."""
    return str(text).lower()

def tokenize(text: str) -> List[str]:
    """Tahap 3 - Tokenizing."""
    return str(text).split()

def _expand_normalized_value(value) -> List[str]:
    """Ubah nilai kamus menjadi daftar token."""
    if isinstance(value, list):
        return [str(x).lower() for x in value]

    value = str(value).lower()

    if " " in value and "_" not in value:
        return value.split()

    return [value]

def _is_negation_safe_phrase(key: str) -> bool:
    """
    Phrase yang diawali kata negasi tidak diterapkan.
    Contoh:
    "tidak_menyenangkan" tidak boleh dinormalisasi menjadi bentuk yang
    menghilangkan kata "tidak", karena polaritas negasi harus diproses
    pada tahap negation handling.
    """
    first_token = key.split("_")[0]
    return first_token not in NEGATION_WORDS

def _legacy_normalize_slang(tokens: List[str]) -> List[str]:
    """
    Tahap 4 - Normalisasi.
    1. Phrase rules menggunakan greedy longest-match.
    2. Token-level rules menggunakan slang dictionary, kemudian
       normalization dictionary.
    """
    out: List[str] = []
    i = 0
    total = len(tokens)


    while i < total:
        matched = False

        # ---------------------------------------------------------------
        # 1. Phrase rules
        # ---------------------------------------------------------------
        max_span = min(MAX_PHRASE_TOKENS, total - i)

        for span in range(max_span, 1, -1):
            key = "_".join(tokens[i:i + span])

            value = NORMALIZATION_DICT.get(key)

            if value is None:
                continue

            if not _is_negation_safe_phrase(key):
                # Jangan buang kata negasi.
                continue

            out.extend(_expand_normalized_value(value))
            i += span
            matched = True
            break

        if matched:
            continue

        # ---------------------------------------------------------------
        # 2. Token-level rules
        # ---------------------------------------------------------------
        token = tokens[i]
        key = token.lower()

        value = SLANG_DICT.get(
            key,
            NORMALIZATION_DICT.get(key, token),
        )

        out.extend(_expand_normalized_value(value))
        i += 1

    return out

def _legacy_handle_negation(tokens: List[str]) -> List[str]:
    """
    Tahap 5 - Negation handling.
    Contoh:
    ["tidak", "bagus"] -> ["tidak_bagus"]
    """
    out: List[str] = []
    i = 0

    while i < len(tokens):
        token = tokens[i]

        if token in NEGATION_WORDS and i + 1 < len(tokens):
            out.append(f"{token}_{tokens[i + 1]}")
            i += 2
        else:
            out.append(token)
            i += 1

    return out

def _legacy_remove_stopwords(
    tokens: List[str],
    exclude_negations: bool = True,
) -> List[str]:
    """
    Tahap 6 - Stopword removal.
    Token gabungan negasi seperti "tidak_bagus" selalu dipertahankan.
    """
    out: List[str] = []

    for token in tokens:
        # Token gabungan negasi harus selalu dipertahankan.
        if (
            exclude_negations
            and "_" in token
            and any(
                token.startswith(f"{negation}_")
                for negation in NEGATION_WORDS
            )
        ):
            out.append(token)
            continue

        if token in PROTECTED or token not in ALL_STOPWORDS:
            out.append(token)

    return out

def _legacy_stem_tokens(tokens: List[str]) -> List[str]:
    """
    Tahap 7 - Stemming.
    Token gabungan negasi diproses per bagian:
    "tidak_bagus" -> "tidak_bagus"
    dengan stemming pada masing-masing bagian.
    """
    result: List[str] = []

    for token in tokens:
        if "_" in token:
            prefix, base = token.split("_", 1)

            stemmed_prefix = STEMMER.stem(prefix)
            stemmed_base = STEMMER.stem(base)

            result.append(
                f"{stemmed_prefix}_{stemmed_base}"
            )
        else:
            result.append(STEMMER.stem(token))

    return result

# ---------------------------------------------------------------------------
# MAIN PREPROCESSING API
# ---------------------------------------------------------------------------

def _legacy_preprocess_text(
    text: str,
    return_steps: bool = False,
):
    """
    Jalankan seluruh tahapan preprocessing secara berurutan.
    """
    steps = {}

    # 1. Cleaning
    s = _legacy_clean_text(text)
    steps["1_cleaning"] = s

    # 2. Case folding
    s = case_fold(s)
    steps["2_case_folding"] = s

    # 3. Tokenizing
    t = tokenize(s)
    steps["3_tokenizing"] = t

    # 4. Normalisasi
    t = _legacy_normalize_slang(t)
    steps["4_normalization"] = t

    # 5. Negation handling
    t = _legacy_handle_negation(t)
    steps["5_negation"] = t

    # 6. Stopword removal
    t = _legacy_remove_stopwords(t)
    steps["6_stopwords"] = t

    # 7. Stemming
    t = _legacy_stem_tokens(t)
    steps["7_stemming"] = t

    final = " ".join(t)

    if return_steps:
        return final, steps

    return final


def clean_text(text: str) -> str:
    if text is None or pd.isna(text):
        return ""
    return _legacy_clean_text(unicodedata.normalize("NFKC", str(text)).replace("_", " "))


def normalize_slang(tokens: List[str], *, version: str = PREPROCESSING_VERSION) -> List[str]:
    """Cocokkan frasa terpanjang atau variasi ejaan dari kamus terkurasi."""
    rules, max_words = _NORMALIZATION_PROFILES[version]
    result = []
    position = 0
    while position < len(tokens):
        for size in range(min(max_words, len(tokens) - position), 0, -1):
            values = rules.get(tuple(tokens[position:position + size]))
            if values is not None:
                result.extend(values)
                position += size
                break
        else:
            result.append(tokens[position])
            position += 1
    return result


def handle_negation(tokens: List[str], *, version: str = PREPROCESSING_VERSION) -> List[str]:
    """Gabungkan negasi dengan sasaran di klausa yang sama."""
    target_phrases = NEGATION_TARGET_PHRASES_V2 if version == SKRIPSI_V2_VERSION else NEGATION_TARGET_PHRASES
    result = []
    position = 0
    while position < len(tokens):
        token = tokens[position]
        if token not in ACTIVE_NEGATIONS or position + 1 == len(tokens):
            result.append(token)
            position += 1
            continue
        target = position + 1
        if (token, tokens[target]) in NEGATION_IDIOMS:
            result.append("_".join(tokens[position:target + 1]))
            position = target + 1
            continue
        while target < len(tokens) and tokens[target] in NEGATION_MODIFIERS:
            target += 1
        if target == len(tokens) or tokens[target] in ACTIVE_NEGATIONS | CONTRAST_WORDS:
            result.append(token)
            position += 1
            continue
        end = target + 1
        if tuple(tokens[target:target + 2]) in target_phrases:
            end += 1
        result.append("_".join(tokens[position:end]))
        position = end
    return result


def remove_stopwords(tokens: List[str], exclude_negations: bool = True) -> List[str]:
    return [token for token in tokens if token not in EFFECTIVE_STOPWORDS
            or (exclude_negations and token.partition("_")[1] and token.split("_", 1)[0] in ACTIVE_NEGATIONS)]


def stem_tokens(tokens: List[str], *, version: str = PREPROCESSING_VERSION) -> List[str]:
    preserved = PRESERVED_STEMS if version == SKRIPSI_V2_VERSION else CONTEXT_PRESERVED_STEMS

    def stem(word):
        return word if word in preserved or word in ACTIVE_NEGATIONS else STEMMER.stem(word)

    return ["_".join(map(stem, token.split("_"))) for token in tokens]


def _join_clauses(groups):
    """Gabungkan jejak token untuk ditampilkan, dengan posisi klausa tetap tersedia."""
    return [token for group in groups for token in group]


def preprocess_text(text: str, return_steps: bool = False, *, version: str = PREPROCESSING_VERSION):
    if version == LEGACY_VERSION:
        return _legacy_preprocess_text(text, return_steps)
    if version not in _NORMALIZATION_PROFILES:
        raise ValueError(f"Versi preprocessing tidak dikenal: {version}")

    raw = "" if text is None or pd.isna(text) else str(text)
    raw = _URL.sub(lambda m: m[0][len(m[0].rstrip(".,!?;:")):], raw)
    cleaned = [clean_text(clause) for clause in _CLAUSE_BREAK.split(raw)]
    folded = [case_fold(clause) for clause in cleaned]
    tokens = [tokenize(clause) for clause in folded]
    normalized = [normalize_slang(clause, version=version) for clause in tokens]
    scopes = []
    for clause in normalized:
        group = []
        for token in clause:
            if token in CONTRAST_WORDS and group:
                scopes.append(group)
                group = []
            group.append(token)
        if group:
            scopes.append(group)
    negated = [handle_negation(clause, version=version) for clause in scopes]
    no_stop = [remove_stopwords(clause) for clause in negated]
    stemmed = [stem_tokens(clause, version=version) for clause in no_stop]
    final = " ".join(_join_clauses(stemmed))
    if not return_steps:
        return final
    return final, {
        "1_cleaning": " ".join(filter(None, cleaned)),
        "2_case_folding": " ".join(filter(None, folded)),
        "3_tokenizing": _join_clauses(tokens),
        "4_normalization": _join_clauses(normalized),
        "5_negation": _join_clauses(negated),
        "6_stopwords": _join_clauses(no_stop),
        "7_stemming": _join_clauses(stemmed),
        "7_stemming_clauses": [clause for clause in stemmed if clause],
    }

def preprocess_dataframe(
    df,
    text_column: str = "content",
    show_progress: bool = True,
    *,
    drop_empty: bool = True,
    include_metadata: bool = False,
):
    """
    Preprocessing seluruh DataFrame.
    Output menambahkan kolom:
    processed_text
    """
    if text_column not in df.columns:
        raise KeyError(
            f"Kolom '{text_column}' tidak ditemukan. "
            f"Kolom tersedia: {list(df.columns)}"
        )

    result = df.copy()

    prepare = (lambda text: preprocess_text(text, return_steps=True)) if include_metadata else preprocess_text
    source = result[text_column].fillna("")
    if show_progress:
        from tqdm import tqdm
        tqdm.pandas(desc="Preprocessing")
        processed = source.progress_apply(prepare)
    else:
        processed = source.apply(prepare)

    if include_metadata:
        result["processed_text"] = processed.map(lambda row: row[0])
        result["processed_clauses"] = processed.map(lambda row: json.dumps(row[1]["7_stemming_clauses"], ensure_ascii=False))
        result["preprocessing_version"] = PREPROCESSING_VERSION
    else:
        result["processed_text"] = processed

    if drop_empty:
        result = result[result["processed_text"].str.strip().ne("")].copy()

    return result.reset_index(drop=True)


PREPROCESSING_STAGES = {
    "input": ("Teks masukan kosong", "00_masukan_kosong.csv"),
    "1_cleaning": ("Cleaning", "01_cleaning.csv"),
    "2_case_folding": ("Case Folding", "02_case_folding.csv"),
    "3_tokenizing": ("Tokenizing", "03_tokenizing.csv"),
    "4_normalization": ("Normalisasi Slang + Phrase", "04_normalization.csv"),
    "5_negation": ("Negation Handling", "05_negation.csv"),
    "6_stopwords": ("Stopword Removal", "06_stopwords.csv"),
    "7_stemming": ("Stemming", "07_stemming.csv"),
}
PREPROCESSING_AUDIT = "stage2_seleksi_preprocessing.csv"
PREPROCESSING_SUMMARY = "stage2_ringkasan_preprocessing.csv"


def preprocess_with_audit(df, text_column="content", *, show_progress=False):
    """Jalankan transformasi sekali dan catat lokasi pertama teks menjadi kosong."""
    rows = df.reset_index(drop=True)
    source = rows[text_column].fillna("").astype(str)
    texts = source
    if show_progress:
        from tqdm import tqdm
        texts = tqdm(source, desc="Preprocessing")
    processed = [preprocess_text(text, return_steps=True) for text in texts]
    result = rows.assign(
        processed_text=pd.Series([final for final, _ in processed], dtype=str),
        preprocessing_version=PREPROCESSING_VERSION,
        processed_clauses=[json.dumps(steps["7_stemming_clauses"], ensure_ascii=False) for _, steps in processed],
    )
    audit = result.copy()
    audit.insert(0, "source_row", range(1, len(audit) + 1))
    first_empty = pd.Series("", index=rows.index, dtype=str)
    first_empty.loc[source.str.strip().eq("")] = "input"
    previous = source
    summary = []
    for step in list(PREPROCESSING_STAGES)[1:]:
        values = [steps[step] for _, steps in processed]
        current = pd.Series([" ".join(value) if isinstance(value, list) else value for value in values], dtype=str)
        audit[step] = current
        before, after = previous.str.strip().ne(""), current.str.strip().ne("")
        newly_empty = before & ~after
        first_empty.loc[newly_empty & first_empty.eq("")] = step
        summary.append({
            "tahap": step, "masuk": int(before.sum()), "teks_berubah": int(previous.ne(current).sum()),
            "menjadi_kosong": int(newly_empty.sum()), "tersisa": int(after.sum()),
            "jumlah_token": int(current.str.split().str.len().sum()), "jumlah_baris": len(rows),
        })
        previous = current
    audit["tahap_pertama_kosong"] = first_empty
    empty = result["processed_text"].str.strip().eq("")
    audit["status"] = "KEEP_FOR_CLEANING"
    audit.loc[empty, "status"] = "CANDIDATE_EMPTY_AFTER_PREPROCESSING"
    return result, audit, pd.DataFrame(summary)


def report_preprocessing(output_dir, audit, summary):
    audit.to_csv(output_dir / PREPROCESSING_AUDIT, index=False, sep=";", encoding="utf-8-sig")
    summary.to_csv(output_dir / PREPROCESSING_SUMMARY, index=False, sep=";", encoding="utf-8-sig")
    empty = audit.loc[audit["status"].eq("CANDIDATE_EMPTY_AFTER_PREPROCESSING")]
    folder = export_selections(empty, output_dir, "preprocessing", PREPROCESSING_STAGES, column="tahap_pertama_kosong")
    print_stage_summary("RINGKASAN PER TAHAP PREPROCESSING", summary)
    print("Kolom masuk dan tersisa menghitung teks terisi. Kolom jumlah_baris menghitung seluruh baris.")
    print(f"Teks masukan kosong: {empty['tahap_pertama_kosong'].eq('input').sum():,}")
    print(f"Total kandidat kosong untuk cleaning: {len(empty):,}")
    print(f"Kandidat teks kosong: {folder}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _resolve_project_path(path_value: str) -> Path:
    """Resolve relative paths against the project root."""
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Preprocessing teks canonical 7 tahap untuk "
            "Sentiment Analysis Wayground."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--input",
        default="data/02_data_akhir.csv",
        help="CSV input. Default: data/02_data_akhir.csv",
    )
    parser.add_argument(
        "--output",
        default="data/pipeline_output/stage2_preprocessed_all.csv",
        help="CSV hasil preprocessing lengkap untuk pipeline.clean_data.",
    )
    parser.add_argument(
        "--text-column",
        default="content",
        help="Kolom teks sumber. Default: content.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Nonaktifkan progress bar.",
    )

    args = parser.parse_args()

    input_path = _resolve_project_path(args.input)
    output_path = _resolve_project_path(args.output)

    print("=" * 80)
    print("STAGE 2 - PREPROCESSING TEKS CANONICAL")
    print("=" * 80)
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Input        : {input_path}")
    print(f"Output       : {output_path}")
    print(f"Text column  : {args.text_column}")
    print()
    print("URUTAN 7 TAHAP:")
    print("1. Cleaning")
    print("2. Case Folding")
    print("3. Tokenizing")
    print("4. Normalisasi Slang + Phrase")
    print("5. Negation Handling")
    print("6. Stopword Removal")
    print("7. Stemming")
    print("=" * 80)

    if not input_path.exists():
        raise FileNotFoundError(
            f"File input tidak ditemukan:\n{input_path}"
        )

    if input_path.suffix.lower() != ".csv":
        raise ValueError(f"File input harus CSV: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 1. LOAD DATA
    # -----------------------------------------------------------------------
    print("\n[1/3] Membaca dataset...")
    df = pd.read_csv(input_path, sep=detect_delimiter(input_path), encoding="utf-8-sig", keep_default_na=False,
                     dtype={args.text_column: str, "reviewId": str, "appVersion": str})

    print(f"      Data input : {len(df):,}")
    print(f"      Kolom      : {list(df.columns)}")

    if args.text_column not in df.columns:
        raise KeyError(
            f"Kolom '{args.text_column}' tidak ditemukan.\n"
            f"Kolom tersedia: {list(df.columns)}"
        )

    # -----------------------------------------------------------------------
    # 2. RUN ALL 7 STAGES
    # -----------------------------------------------------------------------
    print("\n[2/3] Menjalankan preprocessing 7 tahap...")
    print("      Cleaning -> Case Folding -> Tokenizing ->")
    print("      Normalisasi -> Negation Handling ->")
    print("      Stopword Removal -> Stemming")

    result, audit, summary = preprocess_with_audit(
        df, text_column=args.text_column, show_progress=not args.no_progress,
    )

    # -----------------------------------------------------------------------
    # 3. SAVE
    # -----------------------------------------------------------------------
    print("\n[3/3] Menyimpan hasil...")
    result.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )
    report_preprocessing(output_path.parent, audit, summary)

    print()
    print("=" * 80)
    print("STAGE 2 - PREPROCESSING SELESAI")
    print("=" * 80)
    print(f"Data input       : {len(df):,}")
    print(f"Data output      : {len(result):,}")
    print(f"Teks kosong untuk tahap cleaning: {result['processed_text'].str.strip().eq('').sum():,}")
    print(f"Output           : {output_path}")
    print()
    print("7 tahap preprocessing yang dijalankan:")
    print("[1] Cleaning")
    print("[2] Case Folding")
    print("[3] Tokenizing")
    print("[4] Normalisasi Slang + Phrase")
    print("[5] Negation Handling")
    print("[6] Stopword Removal")
    print("[7] Stemming")
    print("=" * 80)

if __name__ == "__main__":
    main()
