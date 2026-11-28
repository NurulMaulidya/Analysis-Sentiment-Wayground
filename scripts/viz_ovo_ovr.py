"""Visualisasi Eksperimen 6 yang dirujuk oleh konfigurasi final."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from shutil import copy2

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.run_pipeline import STAGE5_HOLDOUT
from scripts.experiments.common import OUTPUT_DIR as EXPERIMENTS_DIR
from scripts.experiments.common import load_development_cohort, load_locked_experiment
from shared.final_config import (
    FINAL_EVALUATION_PATH,
    matches_training_identity,
    model_configuration_sha256,
    verify_best_config_agrees,
)

OUTPUT_DIR = EXPERIMENTS_DIR / "ovo_ovr"
STRATEGY_NAMES = {"ovo": "OvO", "ovr": "OvR"}
COLORS = ("#215D94", "#BC520F")


def validate_comparison(experiment, lock, identity):
    dataset = experiment["dataset"]
    methodology = experiment["methodology"]
    chain = experiment["artifact_chain"]
    model = lock["model"]
    if (
        dataset["rows_total"] != identity["dataset_rows"]
        or dataset["rows_development_train"] != identity["development_rows"]
        or dataset["rows_holdout"] != identity["holdout_rows"]
        or methodology["cv_folds"] != identity["cv_folds"]
        or methodology["holdout_used_for_selection"] is not False
    ):
        raise ValueError("Ukuran data atau metodologi Eksperimen 6 berbeda dari Stage 5.")
    if (
        chain["tfidf"] != model["tfidf"]
        or any(chain["svm"][key] != model["svm"][key] for key in ("kernel", "C", "gamma"))
        or chain["imbalance"]["method"] != model["imbalance"]["method"]
    ):
        raise ValueError("Parameter pembanding Eksperimen 6 berbeda dari model final.")

    strategies = {row["strategy"]: row for row in experiment["strategies"]}
    if len(experiment["strategies"]) != 2 or strategies.keys() != STRATEGY_NAMES.keys():
        raise ValueError("Eksperimen 6 harus memuat satu hasil untuk masing-masing strategi OvO dan OvR.")
    winner = max(
        strategies,
        key=lambda name: (strategies[name]["mean_f1_macro"], -strategies[name]["std_f1_macro"]),
    )
    if (
        winner != experiment["winner_by_cv_f1_macro"]
        or winner != model["multiclass"]["strategy"]
    ):
        raise ValueError("Strategi terpilih pada Eksperimen 6 berbeda dari model final.")
    return strategies, winner


def save_plot(fig, directory, filename):
    path = directory / filename
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[SAVE] {filename}")


def plot_scores(ax, strategies, labels, values, *, ceiling=1.12, deviations=None, unit="%"):
    x = np.arange(len(labels))
    width = 0.34
    for index, (strategy, name) in enumerate(STRATEGY_NAMES.items()):
        scores = np.asarray(values(strategies[strategy])) * 100
        uncertainty = None if deviations is None else np.asarray(deviations(strategies[strategy])) * 100
        bars = ax.bar(
            x + (index - 0.5) * width, scores, width, label=name, color=COLORS[index],
            yerr=uncertainty, capsize=4,
        )
        annotations = [f"{score:.2f}{unit}" for score in scores]
        ax.bar_label(bars, labels=annotations, padding=4, fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, ceiling * 100)
    ax.legend(loc="upper right", ncols=2)


def plot_results(directory, strategies, classes, cv_folds):
    def accuracy(row):
        return [row["mean_accuracy"]]

    def macro_f1(row):
        return [row["mean_f1_macro"]]

    def neutral(row):
        scores = row["oof_classification_report"]["netral"]
        return [scores[key] for key in ("precision", "recall", "f1-score")]

    for filename, title, label, scores, std_key in (
        ("accuracy_comparison.png", "Akurasi validasi silang", "Akurasi", accuracy, "std_accuracy"),
        ("f1_comparison.png", "Macro F1 validasi silang", "Macro F1", macro_f1, "std_f1_macro"),
    ):
        fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
        plot_scores(ax, strategies, [label], scores, deviations=lambda row: [row[std_key]])
        ax.set(title=f"{title} ({cv_folds} fold)", ylabel="Skor (%)")
        save_plot(fig, directory, filename)

    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    plot_scores(ax, strategies, ["Presisi", "Recall", "F1"], neutral)
    support = strategies["ovo"]["oof_classification_report"]["netral"]["support"]
    ax.set(title=f"Kelas Netral dari prediksi out-of-fold (n={support:,.0f})", ylabel="Skor (%)")
    save_plot(fig, directory, "neutral_class_performance.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), layout="constrained")
    names = [label.capitalize() for label in classes]
    for ax, (strategy, name) in zip(axes, STRATEGY_NAMES.items()):
        counts = np.asarray(strategies[strategy]["oof_confusion_matrix"])
        totals = counts.sum(axis=1, keepdims=True)
        proportions = np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals != 0)
        matrix = ax.imshow(proportions, cmap="Blues", vmin=0, vmax=1)
        for (i, j), count in np.ndenumerate(counts):
            ratio = proportions[i, j]
            ax.text(j, i, f"{count}\n({ratio:.1%})", ha="center", va="center",
                    color="white" if ratio >= 0.6 else "black")
        ax.set(xticks=range(len(names)), xticklabels=names, xlabel="Prediksi",
               yticks=range(len(names)), yticklabels=names, title=name)
    axes[0].set_ylabel("Label aktual")
    fig.colorbar(matrix, ax=axes, label="Proporsi per label aktual", shrink=0.76)
    fig.suptitle("Confusion matrix out-of-fold pada data development")
    save_plot(fig, directory, "confusion_matrix_comparison.png")

    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    max_std = max(row[key] for row in strategies.values() for key in ("std_accuracy", "std_f1_macro"))
    plot_scores(
        ax, strategies, ["Akurasi", "Macro F1"],
        lambda row: [row["std_accuracy"], row["std_f1_macro"]],
        ceiling=max(1.5 * max_std, 0.01), unit=" pp",
    )
    ax.set(title=f"Variasi skor antar-fold ({cv_folds} fold)", ylabel="Simpangan baku (poin persentase)")
    save_plot(fig, directory, "stability_analysis.png")

    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    for (strategy, name), color in zip(STRATEGY_NAMES.items(), COLORS):
        folds = sorted(strategies[strategy]["fold_results"], key=lambda fold: fold["fold"])
        ax.plot([fold["fold"] for fold in folds], [100 * fold["f1_macro"] for fold in folds],
                label=name, marker="o", color=color)
    ax.set(title="Macro F1 pada setiap fold", xlabel="Fold", ylabel="Macro F1 (%)",
           xticks=range(1, cv_folds + 1))
    ax.legend()
    save_plot(fig, directory, "f1_per_fold.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    plot_scores(axes[0], strategies, ["Akurasi", "Macro F1"],
                lambda row: [row["mean_accuracy"], row["mean_f1_macro"]])
    axes[0].set(title=f"Rata-rata CV ({cv_folds} fold)", ylabel="Skor (%)")
    plot_scores(axes[1], strategies, ["Presisi", "Recall", "F1"], neutral)
    axes[1].set(title="Kelas Netral (out-of-fold)", ylabel="Skor (%)")
    fig.suptitle("Perbandingan strategi multiclass pada data development")
    save_plot(fig, directory, "summary_dashboard.png")


def make_report(summary):
    configuration = summary["configuration"]
    tfidf = configuration["tfidf"]
    svm = configuration["svm"]
    strategies = summary["strategies"]
    winner = summary["winner"]
    other = next(strategy for strategy in strategies if strategy != winner)
    difference = strategies[winner]["mean_f1_macro"] - strategies[other]["mean_f1_macro"]
    holdout = summary["final_holdout_metrics"]
    lines = [
        "EKSPERIMEN 6 - PERBANDINGAN OvO DAN OvR",
        "=" * 68,
        f"Sumber: {summary['source']}",
        f"Model final: {summary['model_version']}",
        f"Dataset: {summary['canonical_rows']:,} ulasan",
        f"Development untuk CV: {summary['development_rows']:,} ulasan",
        f"Holdout untuk evaluasi final: {summary['holdout_rows']:,} ulasan",
        f"CV: {summary['cv_folds']} fold, seed {summary['random_state']}",
        f"TF-IDF: max_features={tfidf['max_features']}, ngram_range={tuple(tfidf['ngram_range'])}, "
        f"sublinear_tf={tfidf['sublinear_tf']}, min_df={tfidf['min_df']}, max_df={tfidf['max_df']}",
        f"SVM: kernel={svm['kernel']}, C={svm['C']:g}, gamma={svm['gamma']}, class_weight={svm['class_weight']}",
        f"Penanganan ketimpangan kelas: {configuration['imbalance']['method']}",
        "",
    ]
    for strategy, name in STRATEGY_NAMES.items():
        scores = strategies[strategy]
        neutral = scores["oof_classification_report"]["netral"]
        lines.extend([
            name,
            f"  Akurasi CV: {scores['mean_accuracy']:.4f} +/- {scores['std_accuracy']:.4f}",
            f"  Macro F1 CV: {scores['mean_f1_macro']:.4f} +/- {scores['std_f1_macro']:.4f}",
            f"  Netral out-of-fold (n={neutral['support']:.0f}): presisi={neutral['precision']:.4f}, "
            f"recall={neutral['recall']:.4f}, F1={neutral['f1-score']:.4f}",
        ])
    lines.extend([
        "",
        f"Strategi final: {STRATEGY_NAMES[winner]} berdasarkan Macro F1 CV "
        f"(selisih {100 * difference:.2f} poin persentase).",
        "Simpangan baku menunjukkan variasi skor antar-fold. Waktu pelatihan tidak dicatat di artefak.",
        "",
        f"Evaluasi holdout model final {STRATEGY_NAMES[winner]}: "
        f"akurasi={holdout['accuracy']:.4f}, Macro F1={holdout['f1_macro']:.4f}.",
    ])
    return "\n".join(lines) + "\n"


def main():
    lock = verify_best_config_agrees()
    _, _, identity, _ = load_development_cohort(split_dir=STAGE5_HOLDOUT.parent)
    if lock.get("input_identity") != identity:
        raise ValueError("Konfigurasi terkunci berbeda dari dataset atau split Stage 5 aktif.")

    source, experiment = load_locked_experiment(lock, 6, identity)
    strategies, winner = validate_comparison(experiment, lock, identity)
    evaluation = json.loads(FINAL_EVALUATION_PATH.read_text(encoding="utf-8-sig"))
    training_identity = {
        **{key: identity[key] for key in ("dataset_sha256", "development_sha256", "holdout_sha256")},
        "config_sha256": model_configuration_sha256(),
    }
    if not matches_training_identity(evaluation, training_identity, "configuration"):
        raise ValueError("Evaluasi final berbeda dari lock dan split Stage 5 aktif.")

    summary = {
        "status": "PASS",
        "source": str(source),
        "source_sha256": lock["experiment_verification"]["results"]["experiment_6"]["sha256"],
        "model_version": evaluation["model_version"],
        "canonical_rows": identity["dataset_rows"],
        "development_rows": identity["development_rows"],
        "holdout_rows": identity["holdout_rows"],
        "random_state": identity["random_state"],
        "cv_folds": identity["cv_folds"],
        "holdout_used_for_selection": experiment["methodology"]["holdout_used_for_selection"],
        "selection_metric": experiment["methodology"]["selection_metric"],
        "configuration": evaluation["configuration"],
        "winner": winner,
        "strategies": strategies,
        "final_holdout_metrics": evaluation["holdout_metrics"],
    }
    archive = EXPERIMENTS_DIR.parent / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f_ovo_ovr")
    archive.mkdir(parents=True, exist_ok=False)
    with plt.style.context("seaborn-v0_8-whitegrid"):
        plot_results(archive, strategies, experiment["dataset"]["classes"], identity["cv_folds"])
    summary["figures"] = sorted(path.name for path in archive.glob("*.png"))
    report = make_report(summary)
    (archive / "experiment_report.txt").write_text(report, encoding="utf-8")
    (archive / "experiment_6_ovo_ovr_visualization_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in archive.iterdir():
        copy2(path, OUTPUT_DIR / path.name)
    print(f"\n{report}\n[PASS] {len(summary['figures'])} grafik disimpan di {OUTPUT_DIR}")
    print(f"Arsip run: {archive}")


if __name__ == "__main__":
    main()
