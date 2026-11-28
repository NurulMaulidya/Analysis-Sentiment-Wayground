"""Kamus sentimen terkurasi dan pencocokan token serta frasa per klausa."""
from __future__ import annotations

import math
from copy import copy
from pathlib import Path

from .constants import ACTIVE_NEGATIONS, NEGATIVE_LEXICON_PATH, POSITIVE_LEXICON_PATH
from .final_config import NEUTRAL_THRESHOLD
from .labels import distribution, to_display
from .preprocessing import NEGATION_IDIOMS, NEGATION_MODIFIERS


def _read_lexicon_file(path: Path, polarity: str) -> dict[str, float]:
    """Baca bobot dan tolak baris yang dapat mengubah isi kamus secara diam-diam."""
    path = Path(path)
    weights = {}
    sign = {"positive": 1, "negative": -1}[polarity]
    header_keys = {"word", "kata", "term", "token"}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for number, raw in enumerate(stream, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.casefold() in header_keys:
                continue
            delimiter = next((sep for sep in ("\t", ",", ";") if sep in line), "\t")
            fields = line.split(delimiter)
            if len(fields) != 2:
                raise ValueError(f"Format lexicon tidak sah pada {path.name}:{number}: harus terdiri dari 2 kolom")
            word, score = (field.strip().strip('"').strip("'") for field in fields)
            key = " ".join(word.casefold().split())
            if key in header_keys and score.casefold() in {"weight", "score", "bobot", "nilai"}:
                continue
            if not key:
                raise ValueError(f"Kata kosong pada {path.name}:{number}")
            try:
                weight = float(score.replace(",", "."))
            except ValueError as exc:
                raise ValueError(f"Bobot tidak numerik pada {path.name}:{number}: {score!r}") from exc
            if not math.isfinite(weight) or weight * sign <= 0:
                raise ValueError(f"Bobot {polarity} tidak sah pada {path.name}:{number}: {key!r}")
            if key in weights:
                raise ValueError(f"Entri duplikat pada {path.name}:{number}: {key!r}")
            weights[key] = weight
    if not weights:
        raise ValueError(f"Lexicon kosong setelah parsing: {path}")
    return weights


class TwoLexicon:
    """Scorer utama dengan dua kamus dan opsi ekspansi terpisah untuk eksperimen."""

    def __init__(self, *, positive_path: Path = POSITIVE_LEXICON_PATH, negative_path: Path = NEGATIVE_LEXICON_PATH):
        self.positive_lexicon = _read_lexicon_file(positive_path, "positive")
        self.negative_lexicon = _read_lexicon_file(negative_path, "negative")
        overlap = self.positive_lexicon.keys() & self.negative_lexicon.keys()
        if overlap:
            raise ValueError(f"Konflik polaritas pada {len(overlap)} entri lexicon. Contoh: {sorted(overlap)[:20]}")
        self.expanded_positive = {}
        self.expanded_negative = {}
        self.neutral_lexicon = {}
        self.oov_words = {}
        self._baseline = None
        self._index_weights()

        print("[LEXICON] MODE: TWO-LEXICON ONLY")
        print("[LEXICON] Neutral lexicon: DISABLED")
        print("[LEXICON] InSet expansion: DISABLED")
        print("[LEXICON] OOV auto-expansion: DISABLED")
        print(f"[LEXICON] Positive words: {len(self.positive_lexicon)}")
        print(f"[LEXICON] Negative words: {len(self.negative_lexicon)}")
        print(f"[LEXICON] Cross-polarity overlap: {len(overlap)}")

    def _index_weights(self):
        self._combined = self.positive_lexicon | self.negative_lexicon | self.expanded_positive | self.expanded_negative
        self._phrases = {}
        self._single_weights = {}
        for key, weight in self._combined.items():
            words = tuple(key.split())
            if len(words) == 1:
                self._single_weights[key] = weight
            else:
                self._phrases.setdefault(words[0], {})[words] = weight
        self._max_spans = {first: max(map(len, phrases)) for first, phrases in self._phrases.items()}

    def get_combined_lexicons(self) -> dict[str, float]:
        return self._combined

    def with_expansion(self, entries: dict[str, float]) -> TwoLexicon:
        weights = {}
        for term, weight in entries.items():
            key = " ".join(term.casefold().split())
            if not key or not math.isfinite(weight) or not weight:
                raise ValueError(f"Entri ekspansi tidak sah: {term!r}")
            if key in self._combined or key in weights:
                raise ValueError(f"Entri ekspansi menimpa kata yang sudah dikenal: {term!r}")
            weights[key] = weight
        expanded = copy(self)
        expanded._baseline = self
        expanded.expanded_positive = self.expanded_positive | {key: value for key, value in weights.items() if value > 0}
        expanded.expanded_negative = self.expanded_negative | {key: value for key, value in weights.items() if value < 0}
        expanded._index_weights()
        return expanded

    def classify_token(self, token: str) -> float:
        token = str(token).strip().casefold()
        parts = tuple(token.split("_"))
        if len(parts) > 1 and parts[0] in ACTIVE_NEGATIONS:
            if parts[:2] in NEGATION_IDIOMS:
                return 0.0
            direct = self._single_weights.get(token, self._phrases.get(parts[0], {}).get(parts))
            if direct is not None:
                return direct
            target = tuple(word for word in parts[1:] if word not in NEGATION_MODIFIERS)
            if not target:
                return 0.0
            weight = self._phrases.get(target[0], {}).get(target, self._single_weights.get(target[-1], 0.0))
            return min(0.0, -weight) if parts[0] == "jangan" else -weight
        if token in ACTIVE_NEGATIONS or token in NEGATION_MODIFIERS:
            return 0.0
        return self._single_weights.get(token, 0.0)

    def _match_tokens(self, tokens):
        words = tuple(str(token).strip().casefold() for token in tokens)
        matches = []
        start = 0
        while start < len(words):
            phrases = self._phrases.get(words[start], {})
            limit = min(len(words) - start, self._max_spans.get(words[start], 1))
            for size in range(limit, 1, -1):
                span = words[start:start + size]
                if span in phrases:
                    matches.append((span, phrases[span]))
                    start += size
                    break
            else:
                matches.append(((words[start],), self.classify_token(words[start])))
                start += 1
        return matches

    def match_tokens(self, tokens) -> list[tuple[tuple[str, ...], float]]:
        """Cocokkan frasa terpanjang dan pakai ekspansi pada rentang tanpa bobot."""
        if self._baseline is None:
            return self._match_tokens(tokens)
        matches = []
        pending = []
        for span, weight in self._baseline.match_tokens(tokens):
            if weight:
                matches.extend(self._match_tokens(pending))
                pending.clear()
                matches.append((span, weight))
            else:
                pending.extend(span)
        matches.extend(self._match_tokens(pending))
        return matches


InSetLexicon = TwoLexicon
LEXICON = TwoLexicon()


def calculate_sentiment_score(tokens, *, scorer: TwoLexicon = LEXICON) -> float:
    return float(sum(weight for _, weight in scorer.match_tokens(tokens)))


def classify_sentiment(text: str, threshold: float = NEUTRAL_THRESHOLD, *, clauses=None, scorer: TwoLexicon = LEXICON) -> dict:
    tokens = text.split() if isinstance(text, str) else []
    groups = clauses if clauses is not None else [tokens]
    total = sum(calculate_sentiment_score(group, scorer=scorer) for group in groups) if tokens else 0.0
    label = "Netral"
    if tokens:
        label = "Positif" if total > threshold else "Negatif" if total < -threshold else "Netral"
    return {
        "label": label, "raw_score": total, "normalized_score": total / len(tokens) if tokens else 0.0,
        "threshold": threshold, "method": "two_lexicon_raw_threshold", "token_count": len(tokens),
    }


def classify_sentiment_tuple(text: str, threshold: float = NEUTRAL_THRESHOLD, *, clauses=None, scorer: TwoLexicon = LEXICON):
    result = classify_sentiment(text, threshold=threshold, clauses=clauses, scorer=scorer)
    return result["label"], result["raw_score"], result["normalized_score"]


def get_label_distribution(df, label_column: str = "sentiment_label") -> dict:
    return {to_display(label): count for label, count in distribution(df[label_column]).items()}


def get_oov_tokens(tokens) -> list[str]:
    return [token for span, weight in LEXICON.match_tokens(tokens) if not weight for token in span]


def get_lexicon_statistics() -> dict:
    return {
        "mode": "TWO-LEXICON ONLY", "positive_words": len(LEXICON.positive_lexicon),
        "negative_words": len(LEXICON.negative_lexicon), "neutral_words": 0,
        "expanded_positive": 0, "expanded_negative": 0, "oov_auto_expansion": False,
        "overlap": len(LEXICON.positive_lexicon.keys() & LEXICON.negative_lexicon.keys()),
    }
