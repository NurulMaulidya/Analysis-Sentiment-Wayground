"""Prepare dan periksa masukan sesuai versi preprocessing pada artefak model."""
import numpy as np
from scipy.sparse import issparse

from shared.preprocessing import LEGACY_VERSION, preprocess_text


def preprocessing_version(pipeline):
    return getattr(pipeline, "wayground_preprocessing_version_", LEGACY_VERSION)


def prepare_model_text(pipeline, text, *, return_steps=False):
    return preprocess_text(text, return_steps=return_steps, version=preprocessing_version(pipeline))


def has_model_features(matrix):
    """Periksa isi setiap baris pada representasi sparse maupun dense."""
    if issparse(matrix):
        return np.asarray((matrix != 0).getnnz(axis=1)) > 0
    return np.any(np.asarray(matrix) != 0, axis=1)


def predict_processed(pipeline, texts):
    """Kembalikan pasangan label dan status untuk setiap teks dalam urutan input."""
    results = [(None, "empty_after_preprocessing") for _ in texts]
    active = [index for index, text in enumerate(texts) if text.strip()]
    if not active:
        return results

    vectorizer = getattr(pipeline, "named_steps", {}).get("tfidf")
    if vectorizer is not None:
        vectors = vectorizer.transform([texts[index] for index in active])
        represented = has_model_features(vectors)
        for index, has_features in zip(active, represented):
            if not has_features:
                results[index] = (None, "out_of_vocabulary")
        active = [index for index, has_features in zip(active, represented) if has_features]
    if active:
        labels = pipeline.predict([texts[index] for index in active])
        for index, label in zip(active, labels):
            results[index] = (str(label), "predicted")
    return results
