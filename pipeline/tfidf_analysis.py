"""


Tahap pipeline: Analisis TF-IDF


================================


Tahap ini memakai konfigurasi TF-IDF yang SUDAH terkunci oleh eksperimen


(Experiment 3) dan disimpan di dua tempat:


    shared/final_config.py        -> sumber kebenaran (FINAL_MODEL_CONFIG)


    output/experiments/best_config.json -> hasil eksperimen yang dikunci


Modul ini memverifikasi kedua sumber tersebut identik sebelum melakukan


apa pun. Bila berbeda, pipeline berhenti dengan pesan yang jelas.


Menghasilkan:


    data/04_tfidf_analysis.xlsx   -> laporan Excel hasil TF-IDF


    output/experiments/tfidf_analysis_results.json -> ringkasan JSON


Catatan metodologis:


    Analisis mentransformasi development Stage 5 dengan vectorizer dari model final.


    Ini mengikuti aturan yang sama dengan scripts/train_final_model.py:


    holdout hanya dipakai satu kali pada evaluasi akhir.


CLI::


    python pipeline/tfidf_analysis.py


    python pipeline/tfidf_analysis.py --top-features 50 --sample-docs 50


"""
from __future__ import annotations

import argparse
import json
import sys
import joblib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from scripts.experiments.common import load_development_cohort  # noqa: E402
from shared.final_config import (  # noqa: E402
    FINAL_METADATA_PATH,
    FINAL_PIPELINE_PATH,
    FINAL_MODEL_CONFIG,
    LABEL_COLUMN,
    RANDOM_STATE,
    TEST_SIZE,
    TEXT_COLUMN,
    TRAIN_TEST_SPLIT_RATIO,
    model_configuration_sha256,
    verify_best_config_agrees,
)



EXCEL_PATH = PROJECT_ROOT / "data" / "04_tfidf_analysis.xlsx"


JSON_PATH = PROJECT_ROOT / "output" / "experiments" / "tfidf_analysis_results.json"


DEFAULT_TOP_FEATURES = 100


DEFAULT_SAMPLE_DOCS = 50


DEFAULT_TOP_PER_DOC = 15


CLASS_ORDER = ["negatif", "netral", "positif"]


# Kandidat lokasi model final. Gunakan --model-path bila project Anda


# menyimpan model pada lokasi yang berbeda.


# Urutan prioritas: artefak final yang dikunci oleh pipeline.

# Jangan mencari .joblib secara acak karena folder dapat berisi artefak lama.

DEFAULT_MODEL_CANDIDATES = [

    # CANONICAL FINAL INFERENCE ARTIFACT

    PROJECT_ROOT / "models" / "final" / "final_pipeline.joblib",


    # Explicit fallback locations only

    PROJECT_ROOT / "output" / "models" / "final_pipeline.joblib",

    PROJECT_ROOT / "models" / "final_pipeline.joblib",

    PROJECT_ROOT / "output" / "experiments" / "final_pipeline.joblib",

    PROJECT_ROOT / "output" / "final_pipeline.joblib",

]


def resolve_model_path(model_path: str | None = None) -> Path:

    """

    Resolve model final secara deterministik.


    Prioritas utama adalah models/final/final_model.joblib. Fallback hanya

    memakai artefak final yang eksplisit. Pencarian rekursif dihapus agar

    model eksperimen lama tidak terpilih secara diam-diam.

    """

    if model_path:

        path = Path(model_path)

        if not path.is_absolute():

            path = PROJECT_ROOT / path

        if path.exists():

            return path

        raise FileNotFoundError(f"Model tidak ditemukan: {path}")


    for path in DEFAULT_MODEL_CANDIDATES:

        if path.exists():

            return path


    raise FileNotFoundError(

        "Model SVM final tidak ditemukan.\n"

        "Jalankan training final terlebih dahulu:\n"

        "  python scripts\\train_final_model.py\n"

        "Atau tentukan model secara eksplisit:\n"

        "  python pipeline\\tfidf_analysis.py --model-path <path_model.joblib>\n"

        "Kandidat yang diperiksa:\n"

        + "\n".join(f"  - {p}" for p in DEFAULT_MODEL_CANDIDATES)

    )


def unwrap_svm_model(model: Any) -> Any:
    """
    Mengambil estimator classifier dari object model.

    Untuk sklearn Pipeline, fungsi ini mengembalikan classifier
    di dalam pipeline, bukan Pipeline penuh. Hal ini penting karena
    fungsi feature importance bekerja langsung pada matriks TF-IDF
    yang sudah terbentuk.

    Mendukung:
    - SVC langsung
    - sklearn Pipeline
    - OneVsOneClassifier / OneVsRestClassifier
    - dictionary yang menyimpan model
    """

    # Pipeline harus diperiksa sebelum hasattr(model, "predict"),
    # karena Pipeline juga memiliki method predict().
    if hasattr(model, "named_steps"):
        for name in ("classifier", "svm", "model", "clf", "svc"):
            if name in model.named_steps:
                estimator = model.named_steps[name]
                if hasattr(estimator, "predict"):
                    return estimator

        if hasattr(model, "steps") and model.steps:
            estimator = model.steps[-1][1]
            if hasattr(estimator, "predict"):
                return estimator

    # Dictionary yang menyimpan model.
    if isinstance(model, dict):
        for key in ("model", "svm_model", "classifier", "clf", "estimator"):
            if key in model:
                estimator = model[key]
                if hasattr(estimator, "named_steps"):
                    return unwrap_svm_model(estimator)
                if hasattr(estimator, "predict"):
                    return estimator

    # Model langsung, misalnya SVC atau OneVsOneClassifier.
    if hasattr(model, "predict"):
        return model

    raise ValueError(
        "Estimator SVM tidak dapat ditemukan dari object model. "
        "Pastikan file .joblib berisi SVC, Pipeline, "
        "OneVsOneClassifier, atau OneVsRestClassifier."
    )

def validate_model_compatibility(

    estimator: Any,

    X_tfidf,

    expected_svm_config: dict[str, Any],

) -> dict[str, Any]:

    """

    Validasi kompatibilitas model final dengan konfigurasi terkunci.


    Mendukung:

    - SVC langsung

    - OneVsOneClassifier(SVC)

    - OneVsRestClassifier(SVC)

    """


    actual_features = int(X_tfidf.shape[1])


    expected_kernel = str(

        expected_svm_config.get("kernel", "")

    ).lower()


    expected_c = float(

        expected_svm_config.get("C", 0.0)

    )


    actual_kernel = ""

    actual_c = None

    actual_n_features = None


    # =========================================================

    # DIRECT SVC

    # =========================================================

    if hasattr(estimator, "kernel") and hasattr(estimator, "C"):

        actual_kernel = str(estimator.kernel).lower()

        actual_c = float(estimator.C)


        actual_n_features = getattr(

            estimator,

            "n_features_in_",

            None,

        )


    # =========================================================

    # ONE-VS-ONE / ONE-VS-REST

    # =========================================================

    elif hasattr(estimator, "estimators_"):


        fitted_estimators = getattr(

            estimator,

            "estimators_",

            [],

        )


        if not fitted_estimators:

            raise RuntimeError(

                "Classifier multiclass belum memiliki estimator terlatih."

            )


        base_estimator = fitted_estimators[0]


        actual_kernel = str(

            getattr(base_estimator, "kernel", "")

        ).lower()


        actual_c = float(

            getattr(base_estimator, "C", 0.0)

        )


        actual_n_features = getattr(

            estimator,

            "n_features_in_",

            None,

        )


        if actual_n_features is None:

            actual_n_features = getattr(

                base_estimator,

                "n_features_in_",

                None,

            )


    # =========================================================

    # FEATURE DIMENSION

    # =========================================================

    if actual_n_features is not None:

        actual_n_features = int(actual_n_features)


    problems = []


    if (

        actual_kernel

        and expected_kernel

        and actual_kernel != expected_kernel

    ):

        problems.append(

            f"kernel model={actual_kernel!r}, "

            f"konfigurasi terkunci={expected_kernel!r}"

        )


    if (

        actual_c is not None

        and not np.isclose(actual_c, expected_c)

    ):

        problems.append(

            f"C model={actual_c}, "

            f"konfigurasi terkunci={expected_c}"

        )


    if (

        actual_n_features is not None

        and actual_n_features != actual_features

    ):

        problems.append(

            f"jumlah fitur model={actual_n_features}, "

            f"fitur TF-IDF saat ini={actual_features}"

        )


    if problems:

        raise RuntimeError(

            "\nMODEL FINAL TIDAK KOMPATIBEL "

            "DENGAN KONFIGURASI TERKUNCI.\n"

            + "\n".join(

                f"  - {item}"

                for item in problems

            )

        )


    return {

        "kernel": actual_kernel,

        "C": actual_c,

        "n_features_in": actual_n_features,

        "tfidf_features": actual_features,

        "compatible": True,

    }


def analyze_svm_feature_importance(


    vectorizer: TfidfVectorizer,


    svm_model: Any,


    X_tfidf,


    y_true: np.ndarray,


    top_n: int = 10,


    candidate_features: int = 100,


) -> tuple[pd.DataFrame, pd.DataFrame, str]:


    """


    Analisis fitur SVM secara adaptif.


    Linear SVM memakai coef_. SVM non-linear seperti RBF memakai


    permutation importance pada development split.


    """


    estimator = unwrap_svm_model(svm_model)


    feature_names = vectorizer.get_feature_names_out()


    if hasattr(estimator, "coef_"):


        coef = np.asarray(estimator.coef_)


        classes = np.asarray(estimator.classes_)


        if coef.ndim != 2:


            raise ValueError(f"Bentuk coef_ tidak didukung: {coef.shape}")


        if coef.shape[0] == 1 and len(classes) == 2:


            class_coef = np.vstack([-coef[0], coef[0]])


        elif coef.shape[0] == len(classes):


            class_coef = coef


        else:


            raise ValueError(


                f"Dimensi coef_ {coef.shape} tidak sesuai dengan "


                f"jumlah kelas {len(classes)}."


            )


        global_importance = np.sqrt(np.sum(np.square(class_coef), axis=0))


        global_order = np.argsort(global_importance)[::-1][:top_n]


        global_rows = []


        for rank, idx in enumerate(global_order, start=1):


            idx = int(idx)


            strongest_class_idx = int(np.argmax(np.abs(class_coef[:, idx])))


            strongest_class = str(classes[strongest_class_idx])


            strongest_coef = float(class_coef[strongest_class_idx, idx])


            global_rows.append({


                "Peringkat": rank,


                "Fitur": str(feature_names[idx]),


                "Importance Global": round(float(global_importance[idx]), 6),


                "Kelas Terkuat": strongest_class,


                "Koefisien Kelas Terkuat": round(strongest_coef, 6),


                "Metode": "Koefisien Linear SVM",


            })


        global_df = pd.DataFrame(global_rows)


        class_rows = []


        for class_idx, class_name in enumerate(classes):


            order = np.argsort(np.abs(class_coef[class_idx]))[::-1][:top_n]


            for rank, idx in enumerate(order, start=1):


                idx = int(idx)


                coefficient = float(class_coef[class_idx, idx])


                class_rows.append({


                    "Kelas": str(class_name),


                    "Peringkat": rank,


                    "Fitur": str(feature_names[idx]),


                    "Koefisien": round(coefficient, 6),


                    "Absolute Coefficient": round(abs(coefficient), 6),


                    "Metode": "Koefisien Linear SVM",


                })


        return global_df, pd.DataFrame(class_rows), "Koefisien Linear SVM"


        # ==================================================================


    # SVM NON-LINEAR


    # ==================================================================


    # SVM seperti sigmoid, RBF, dan polynomial tidak memiliki coef_.


    #


    # Oleh karena itu digunakan permutation importance.


    #


    # PENTING:


    # Model dilatih menggunakan SELURUH fitur TF-IDF.


    # Karena itu kita tidak boleh memberikan X_candidate


    # yang hanya berisi sebagian fitur langsung ke estimator.


    #


    # Sebagai gantinya, kolom fitur kandidat dipermutasi satu per satu


    # pada matriks X_tfidf lengkap.


    # ==================================================================


    from sklearn.metrics import f1_score


    if X_tfidf.shape[1] != len(feature_names):


        raise ValueError(


            f"Jumlah fitur TF-IDF ({X_tfidf.shape[1]}) tidak sama "


            f"dengan vocabulary vectorizer ({len(feature_names)})."


        )


    # ---------------------------------------------------------


    # Batasi jumlah kandidat fitur agar permutation importance


    # tetap efisien.


    # ---------------------------------------------------------


    candidate_features = max(


        top_n,


        min(int(candidate_features), X_tfidf.shape[1])


    )


    # Fitur kandidat dipilih berdasarkan rata-rata TF-IDF


    mean_tfidf = np.asarray(


        X_tfidf.mean(axis=0)


    ).ravel()


    candidate_idx = np.argsort(


        mean_tfidf


    )[::-1][:candidate_features]


    # ---------------------------------------------------------


    # Baseline prediction


    # ---------------------------------------------------------


    try:


        baseline_pred = np.asarray(


            estimator.predict(X_tfidf)


        )


        baseline = float(


            f1_score(


                y_true,


                baseline_pred,


                average="macro",


                zero_division=0,


            )


        )


    except Exception as exc:


        raise ValueError(


            "Gagal melakukan prediksi baseline pada model SVM. "


            "Pastikan estimator dilatih menggunakan matriks TF-IDF "


            "dengan jumlah fitur yang sama."


        ) from exc


    # ---------------------------------------------------------


    # Manual permutation importance


    # ---------------------------------------------------------


    #


    # Tidak menggunakan sklearn.inspection.permutation_importance


    # karena kita hanya ingin mempermute fitur kandidat tetapi


    # tetap mempertahankan seluruh dimensi X_tfidf.


    # ---------------------------------------------------------


    rng = np.random.RandomState(RANDOM_STATE)


    importance_rows = []


    # Jumlah pengulangan


    n_repeats = 3


    for feature_position, feature_idx in enumerate(candidate_idx):


        feature_idx = int(feature_idx)


        scores = []


        for _ in range(n_repeats):


            # Copy matriks TF-IDF lengkap


            X_permuted = X_tfidf.copy()


            # Ambil satu kolom fitur


            column = X_permuted[:, feature_idx].toarray().ravel()


            # Permutasi nilai fitur


            shuffled_column = column.copy()


            rng.shuffle(shuffled_column)


            # Ganti kolom fitur dengan hasil permutasi            # Ganti kolom fitur tanpa assignment langsung ke CSR.
            #
            # Assignment langsung ke CSR memicu SparseEfficiencyWarning
            # karena struktur sparse harus diubah berulang kali. Rebuild
            # matriks menggunakan hstack agar tetap sparse dan efisien.
            shuffled_sparse = sparse.csr_matrix(
                shuffled_column.reshape(-1, 1)
            )

            X_permuted = sparse.hstack(
                (
                    X_permuted[:, :feature_idx],
                    shuffled_sparse,
                    X_permuted[:, feature_idx + 1:],
                ),
                format="csr",
            )

            # Prediksi ulang


            permuted_pred = np.asarray(


                estimator.predict(X_permuted)


            )


            permuted_f1 = float(


                f1_score(


                    y_true,


                    permuted_pred,


                    average="macro",


                    zero_division=0,


                )


            )


            # Importance = penurunan performa


            score_drop = baseline - permuted_f1


            scores.append(score_drop)


        importance_rows.append(


            {


                "feature_idx": feature_idx,


                "importance": float(np.mean(scores)),


                "importance_std": float(np.std(scores)),


            }


        )


    # ---------------------------------------------------------


    # Urutkan berdasarkan importance


    # ---------------------------------------------------------


    importance_rows.sort(


        key=lambda row: row["importance"],


        reverse=True,


    )


    top_rows = importance_rows[:top_n]


    # ---------------------------------------------------------


    # Global importance dataframe


    # ---------------------------------------------------------


    global_rows = []


    for rank, row in enumerate(top_rows, start=1):


        feature_idx = int(row["feature_idx"])


        global_rows.append(


            {


                "Peringkat": rank,


                "Fitur": str(feature_names[feature_idx]),


                "Importance Global": round(


                    float(row["importance"]),


                    6,


                ),


                "Importance Std": round(


                    float(row["importance_std"]),


                    6,


                ),


                "Baseline Macro F1": round(


                    baseline,


                    6,


                ),


                "Metode": (


                    "Permutation Importance "


                    "- Development"


                ),


            }


        )


    global_df = pd.DataFrame(global_rows)


    # ---------------------------------------------------------


    # Permutation importance tidak memberikan koefisien


    # per kelas seperti Linear SVM.


    # ---------------------------------------------------------


    class_df = pd.DataFrame(


        columns=[


            "Kelas",


            "Peringkat",


            "Fitur",


            "Importance",


            "Metode",


        ]


    )


    return (


        global_df,


        class_df,


        "Permutation Importance - Development",


    )


    return global_df, class_df, "Permutation Importance - Development"


# =============================================================================


# KONFIGURASI


# =============================================================================


def load_fitted_pipeline(path: Path, identity: dict, version: str):
    """Ambil pasangan model dan vectorizer dari training yang sama."""
    model = joblib.load(path)
    if (
        getattr(model, "wayground_dataset_sha256_", None) != identity["dataset_sha256"]
        or getattr(model, "wayground_preprocessing_version_", None) != version
    ):
        raise ValueError(
            "Model berasal dari dataset atau versi preprocessing berbeda. "
            "Jalankan python -m scripts.train_final_model."
        )

    training_identity = getattr(model, "wayground_training_identity_", None)
    if training_identity is None and path.resolve() == FINAL_PIPELINE_PATH.resolve():
        # Model final lama menyimpan identitas lengkap pada metadata kanonis.
        metadata = json.loads(FINAL_METADATA_PATH.read_text(encoding="utf-8-sig"))
        training_identity = metadata.get("identity")
    if training_identity != identity:
        raise ValueError(
            "Identitas split atau konfigurasi training model berbeda. "
            "Jalankan python -m scripts.train_final_model."
        )

    vectorizer = getattr(model, "named_steps", {}).get("tfidf")
    if not isinstance(vectorizer, TfidfVectorizer) or not hasattr(vectorizer, "vocabulary_"):
        raise ValueError("Model final harus memuat vectorizer TF-IDF yang sudah dilatih.")
    return model, vectorizer


# =============================================================================


# ANALISIS


# =============================================================================

def analyze(


    df: pd.DataFrame | None = None,


    top_features: int = DEFAULT_TOP_FEATURES,


    sample_docs: int = DEFAULT_SAMPLE_DOCS,


    top_per_doc: int = DEFAULT_TOP_PER_DOC,


    model_path: str | None = None,


    top_svm_features: int = 10,


) -> dict[str, Any]:


    """


    Hitung TF-IDF pada development split dan susun laporan.


    Mengembalikan dictionary ringkasan yang juga ditulis ke JSON.


    """


    locked = verify_best_config_agrees()
    canonical, development_ids, stage5_identity, dataset_path = load_development_cohort()
    if locked.get("input_identity") != stage5_identity:
        raise ValueError(
            "Konfigurasi terkunci berasal dari dataset atau split lama. "
            "Jalankan python -m scripts.lock_final_config."
        )

    if df is not None:
        columns = ["reviewId", TEXT_COLUMN, LABEL_COLUMN]
        if not set(columns).issubset(df.columns):
            raise ValueError(f"Dataset analisis memerlukan kolom {columns}.")
        supplied = df[columns].reset_index(drop=True).copy()
        supplied[LABEL_COLUMN] = supplied[LABEL_COLUMN].str.strip().str.casefold()
        if not supplied.equals(canonical[columns]):
            raise ValueError("Dataset analisis harus cocok dengan dataset canonical untuk split Stage 5.")

    dev = canonical.iloc[development_ids]
    version = canonical["preprocessing_version"].iloc[0]
    model_identity = {
        **{key: stage5_identity[key] for key in ("dataset_sha256", "development_sha256", "holdout_sha256")},
        "config_sha256": model_configuration_sha256(),
    }
    resolved_model_path = resolve_model_path(model_path)
    svm_model, vectorizer = load_fitted_pipeline(resolved_model_path, model_identity, version)
    estimator = unwrap_svm_model(svm_model)
    tfidf_config = FINAL_MODEL_CONFIG["tfidf"]
    X = vectorizer.transform(dev[TEXT_COLUMN].to_numpy())
    feature_names = vectorizer.get_feature_names_out()
    y = dev[LABEL_COLUMN].to_numpy()
    model_compatibility = validate_model_compatibility(estimator, X, FINAL_MODEL_CONFIG["svm"])
    sparsity = round(1 - X.nnz / (X.shape[0] * X.shape[1]), 6)

    # ------------------------------------------------------------------


    # Statistik global


    # ------------------------------------------------------------------


    mean_tfidf = np.asarray(X.mean(axis=0)).ravel()


    df_counts = np.asarray((X > 0).sum(axis=0)).ravel()


    order = np.argsort(mean_tfidf)[::-1]


    top_global = pd.DataFrame(


        {


            "Peringkat": np.arange(1, len(order) + 1),


            "Fitur": feature_names[order],


            "Rata-rata TF-IDF": np.round(mean_tfidf[order], 6),


            "Document Frequency": df_counts[order],


        }


    )


    top_global = top_global.head(top_features).reset_index(drop=True)


    # ------------------------------------------------------------------


    # Matriks TF-IDF (sampel dokumen x fitur teratas)


    # ------------------------------------------------------------------


    selected = order[: min(sample_docs, X.shape[1])]


    matrix_df = pd.DataFrame(


        X[:, selected].toarray(),


        columns=feature_names[selected],


    )


    matrix_df.insert(0, "Ulasan (dipotong)", [


        str(text)[:60] for text in dev[TEXT_COLUMN].to_numpy()[: len(matrix_df)]


    ])


    matrix_df.insert(1, "Label", y[: len(matrix_df)])


    # ------------------------------------------------------------------


    # Bobot per dokumen (format panjang: satu baris per fitur teratas)


    # ------------------------------------------------------------------


    weight_rows: list[dict[str, Any]] = []


    doc_indices = range(X.shape[0])


    for row_index in doc_indices:


        row = X.getrow(row_index)


        if row.nnz == 0:


            continue


        row_data = row.tocoo()


        pairs = sorted(


            zip(row_data.col, row_data.data),


            key=lambda pair: pair[1],


            reverse=True,


        )[:top_per_doc]


        for column, weight in pairs:


            weight_rows.append(


                {


                    "reviewId": dev["reviewId"].iloc[row_index]


                    if "reviewId" in dev.columns


                    else row_index,


                    "Label": y[row_index],


                    "Teks": str(dev[TEXT_COLUMN].iloc[row_index])[:80],


                    "Peringkat": len(weight_rows),


                    "Fitur": feature_names[column],


                    "Bobot TF-IDF": round(float(weight), 6),


                }


            )


    doc_weights = pd.DataFrame(weight_rows)


    # ------------------------------------------------------------------


    # Istilah teratas per kelas


    # ------------------------------------------------------------------


    class_rows: list[dict[str, Any]] = []


    for label in CLASS_ORDER:


        mask = y == label


        if not mask.any():


            continue


        class_mean = np.asarray(X[mask].mean(axis=0)).ravel()


        class_order = np.argsort(class_mean)[::-1][:top_per_doc]


        for rank, column in enumerate(class_order, start=1):


            class_rows.append(


                {


                    "Kelas": label,


                    "Peringkat": rank,


                    "Fitur": feature_names[column],


                    "Rata-rata TF-IDF": round(float(class_mean[column]), 6),


                }


            )


    class_terms = pd.DataFrame(class_rows)


    # ------------------------------------------------------------------


    # Feature importance SVM linear


    # ------------------------------------------------------------------


    print("\n[MODEL DAN SPLIT]")
    print(f"  Model         : {resolved_model_path}")
    print(f"  Preprocessing : {version}")
    print(f"  Estimator     : {type(estimator).__name__}")
    print(f"  Development   : {len(dev):,} ulasan dari Stage 5")
    print(f"  [OK] Dimensi model dan TF-IDF: {model_compatibility['tfidf_features']:,} fitur")

    svm_global, svm_per_class, svm_importance_method = analyze_svm_feature_importance(


        vectorizer,


        svm_model,


        X,


        y,


        top_n=top_svm_features,


    )


    # ------------------------------------------------------------------


    # Konfigurasi terpakai


    # ------------------------------------------------------------------


    config_rows = [


        {"Parameter": "max_features", "Nilai": tfidf_config["max_features"],


         "Sumber": "Experiment 3 (terkunci)"},


        {"Parameter": "ngram_range", "Nilai": str(tuple(tfidf_config["ngram_range"])),


         "Sumber": "Experiment 3 (terkunci)"},


        {"Parameter": "sublinear_tf", "Nilai": tfidf_config["sublinear_tf"],


         "Sumber": "Experiment 3 (terkunci)"},


        {"Parameter": "min_df", "Nilai": tfidf_config["min_df"],


         "Sumber": "Experiment 3 (terkunci)"},


        {"Parameter": "max_df", "Nilai": tfidf_config["max_df"],


         "Sumber": "Experiment 3 (terkunci)"},


        {"Parameter": "Random State", "Nilai": RANDOM_STATE,


         "Sumber": "Split 80:20 stratifikasi"},


        {"Parameter": "Train/Test Ratio", "Nilai": f"{TRAIN_TEST_SPLIT_RATIO}/{TEST_SIZE}",


         "Sumber": "Metodologi"},


        {"Parameter": "Baris Development", "Nilai": len(dev),


         "Sumber": "Split"},


        {"Parameter": "Baris Holdout", "Nilai": stage5_identity["holdout_rows"],


         "Sumber": "Split"},


        {"Parameter": "Jumlah Fitur Hasil Vektorisasi", "Nilai": int(X.shape[1]),


         "Sumber": "Vectorizer dalam model final"},


        {"Parameter": "Sparsity Matriks", "Nilai": sparsity,


         "Sumber": "Proporsi sel bernilai nol"},


    ]


    config_df = pd.DataFrame(config_rows)


    # ------------------------------------------------------------------


    # Ringkasan


    # ------------------------------------------------------------------


    summary = {


        "status": "ok",


        "dataset": {


            "path": str(dataset_path.relative_to(PROJECT_ROOT)),
            "sha256": stage5_identity["dataset_sha256"],
            "preprocessing_version": version,
            "split_source": "Stage 5",
            "development_sha256": stage5_identity["development_sha256"],
            "holdout_sha256": stage5_identity["holdout_sha256"],


            "total_rows": stage5_identity["dataset_rows"],


            "development_rows": int(len(dev)),


            "holdout_rows": stage5_identity["holdout_rows"],


        },


        "tfidf_configuration": tfidf_config,


        "configuration_source": (


            "shared/final_config.py + output/experiments/best_config.json "


            "(sudah diverifikasi identik)"


        ),


        "vectorizer": {


            "fitted_on": "development Stage 5",
            "source": "vectorizer dalam model final",
            "holdout_used_for_tfidf": False,


            "features": int(X.shape[1]),


            "vocabulary_size": int(len(vectorizer.vocabulary_)),


            "documents": int(X.shape[0]),


            "non_zero_entries": int(X.nnz),


            "sparsity": sparsity,


        },


        "class_distribution": {


            label: int((y == label).sum()) for label in CLASS_ORDER


        },


        "top_global_features": top_global.head(30).to_dict("records"),


        "top_terms_per_class": class_terms.to_dict("records"),


        "svm_feature_importance": svm_global.to_dict("records"),


        "svm_feature_importance_per_class": svm_per_class.to_dict("records"),


        "svm_model_path": str(resolved_model_path),
        "svm_training_identity": model_identity,


        "svm_importance_method": svm_importance_method,


        "outputs": {


            "excel": str(EXCEL_PATH.relative_to(PROJECT_ROOT)),


            "json": str(JSON_PATH.relative_to(PROJECT_ROOT)),


        },


    }


    return {


        "summary": summary,


        "top_global": top_global,


        "matrix": matrix_df,


        "doc_weights": doc_weights,


        "class_terms": class_terms,


        "config": config_df,


        "svm_global": svm_global,


        "svm_per_class": svm_per_class,


    }


def write_excel(result: dict[str, Any], path: Path = EXCEL_PATH) -> None:


    """Tulis laporan Excel hasil TF-IDF."""


    path.parent.mkdir(parents=True, exist_ok=True)


    with pd.ExcelWriter(path, engine="openpyxl") as writer:


        result["config"].to_excel(writer, sheet_name="Konfigurasi", index=False)


        result["top_global"].to_excel(writer, sheet_name="Fitur Teratas", index=False)


        result["class_terms"].to_excel(writer, sheet_name="Istilah per Kelas", index=False)


        result["matrix"].to_excel(writer, sheet_name="Matriks TF-IDF", index=False)


        result["doc_weights"].to_excel(writer, sheet_name="Bobot per Dokumen", index=False)


        result["svm_global"].to_excel(writer, sheet_name="TOP 10 SVM Global", index=False)


        result["svm_per_class"].to_excel(writer, sheet_name="TOP 10 SVM per Kelas", index=False)


    print(f"  [SAVED EXCEL] {path}")


def write_json(summary: dict[str, Any], path: Path = JSON_PATH) -> None:


    """Tulis ringkasan JSON hasil TF-IDF."""


    path.parent.mkdir(parents=True, exist_ok=True)


    with path.open("w", encoding="utf-8") as handle:


        json.dump(summary, handle, indent=2, ensure_ascii=False)


    print(f"  [SAVED JSON ] {path}")


def main() -> int:


    parser = argparse.ArgumentParser(


        description="Analisis TF-IDF dengan konfigurasi eksperimen final.",


    )


    parser.add_argument("--top-features", type=int, default=DEFAULT_TOP_FEATURES)


    parser.add_argument("--sample-docs", type=int, default=DEFAULT_SAMPLE_DOCS)


    parser.add_argument("--top-per-doc", type=int, default=DEFAULT_TOP_PER_DOC)


    parser.add_argument("--model-path", type=str, default=None,


                        help="Path pipeline final TF-IDF + SVM (.joblib)")


    parser.add_argument("--top-svm-features", type=int, default=10,


                        help="Jumlah fitur teratas untuk feature importance SVM")


    args = parser.parse_args()


    print("=" * 80)


    print("ANALISIS TF-IDF - KONFIGURASI EKSPERIMEN FINAL")


    print("=" * 80)


    try:
        result = analyze(
            top_features=args.top_features,
            sample_docs=args.sample_docs,
            top_per_doc=args.top_per_doc,
            model_path=args.model_path,
            top_svm_features=args.top_svm_features,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[FAIL] Analisis TF-IDF: {exc}")
        return 1


    summary = result["summary"]


    print("\n[KONFIGURASI TERKUNCI]")


    for key, value in summary["tfidf_configuration"].items():


        print(f"  {key:<15}: {value}")


    print(f"\n  Sumber          : {summary['configuration_source']}")


    vectorizer_info = summary["vectorizer"]


    print("\n[VEKTORISASI]")


    print(f"  Dokument        : {vectorizer_info['documents']:,}")


    print(f"  Fitur           : {vectorizer_info['features']:,}")


    print(f"  Non-nol         : {vectorizer_info['non_zero_entries']:,}")


    print(f"  Sparsity      : {vectorizer_info['sparsity']:.4f}")


    print("\n[TOP 10 FITUR GLOBAL]")


    for _, row in result["top_global"].head(10).iterrows():


        print(


            f"  {int(row['Peringkat']):>2}. {row['Fitur']:<28} "


            f"mean={row['Rata-rata TF-IDF']:.6f}  df={int(row['Document Frequency'])}"


        )


    print(


        f"\n[TOP {args.top_svm_features} FITUR "


        f"PALING BERPENGARUH TERHADAP SVM]"


    )


    print(


        f"  Metode: {summary['svm_importance_method']}"


    )


    for _, row in result["svm_global"].head(


        args.top_svm_features


    ).iterrows():


        method = summary["svm_importance_method"]


        if method == "Koefisien Linear SVM":


            print(


                f"  {int(row['Peringkat']):>2}. "


                f"{row['Fitur']:<28} "


                f"importance={row['Importance Global']:.6f}  "


                f"kelas={row['Kelas Terkuat']}  "


                f"coef={row['Koefisien Kelas Terkuat']:.6f}"


            )


        else:


            print(


                f"  {int(row['Peringkat']):>2}. "


                f"{row['Fitur']:<28} "


                f"importance={row['Importance Global']:.6f}  "


                f"std={row['Importance Std']:.6f}  "


                f"baseline_f1={row['Baseline Macro F1']:.6f}"


            )


    write_excel(result)


    write_json(summary)


    print("\n" + "=" * 80)


    print("ANALISIS TF-IDF SELESAI")


    print("=" * 80)


    print(f"  Excel : {EXCEL_PATH}")


    print(f"  JSON  : {JSON_PATH}")


    return 0


if __name__ == "__main__":


    raise SystemExit(main())
