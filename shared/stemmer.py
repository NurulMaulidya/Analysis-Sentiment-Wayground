"""
Stemmer Sastrawi dengan kamus berbasis set (performa).

Sastrawi hanya menyediakan ``ArrayDictionary`` yang menyimpan kata dasar
dalam sebuah list. Method ``contains()`` melakukan pemindaian linear, dan
pemindaian itu dipanggil thousands of times per baris ulasan. Akibatnya
preprocessing satu dataset penuh membutuhkan belasan menit.

Modul ini menyediakan kamus dengan struktur ``set`` yang implements
``Sastrawi.Dictionary.DictionaryInterface`` dengan semantik ``contains()``
yang identik, sehingga hasil stemming TIDAK BERUBAH - hanya lebih cepat.
"""
from __future__ import annotations

from typing import Iterable, Optional

from Sastrawi.Dictionary.ArrayDictionary import ArrayDictionary
from Sastrawi.Stemmer.CachedStemmer import CachedStemmer
from Sastrawi.Stemmer.Cache.ArrayCache import ArrayCache
from Sastrawi.Stemmer.Stemmer import Stemmer
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory


class FastDictionary(ArrayDictionary):
    """
    Kamus kata dasar dengan lookup O(1).

    Menggantikan list linear pada ``ArrayDictionary`` dengan set, namun
    mempertahankan API yang sama (contains / count / add / add_words).
    """

    def __init__(self, words: Optional[Iterable[str]] = None):
        super().__init__()
        self._word_set: set[str] = set()
        if words:
            self.add_words(words)

    def contains(self, word) -> bool:
        return word in self._word_set

    def count(self) -> int:
        return len(self._word_set)

    def add(self, word) -> None:
        if not word or word.strip() == "":
            return
        self.words.append(word)
        self._word_set.add(word)

    def add_words(self, words) -> None:
        for word in words:
            self.add(word)


def create_stemmer():
    """Stemmer Sastrawi dengan kamus cepat. Hasil identik dengan default."""
    factory = StemmerFactory()
    words = factory.get_words()
    stemmer = Stemmer(FastDictionary(words))
    return CachedStemmer(ArrayCache(), stemmer)


__all__ = ["FastDictionary", "create_stemmer"]
