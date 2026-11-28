"""
Visualization for OvO vs OvR Experiment Results
=============================================
Creates comparison charts for OvO vs OvR strategies.

Usage:
    python scripts/experiments/viz_ovo_ovr.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

OUTPUT_DIR = Path("output/experiments/ovo_ovr")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)



def annotate_bar_values(ax, bars, values, fmt="{:.2%}", dx=0, dy=4):
    """Tampilkan nilai numerik tepat pada/di atas batang."""
    for bar, value in zip(bars, values):
        if value is None or not np.isfinite(value):
            continue
        ax.annotate(
            fmt.format(float(value)),
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

def annotate_matrix(ax, matrix, as_percent=True):
    """Tampilkan nilai pada setiap sel confusion matrix."""
    arr = np.asarray(matrix, dtype=float)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            value = arr[i, j]
            label = f"{value:.2%}" if as_percent else f"{value:.0f}"
            ax.text(
                j, i, label,
                ha="center", va="center",
                fontsize=9, fontweight="bold",
                color="white" if value > 0.5 else "black",
            )

def load_results():
    """Load experiment results."""
    json_path = OUTPUT_DIR / "ovo_ovr_results.json"
    if json_path.exists():
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None


def plot_accuracy_comparison(results):
    """Plot accuracy comparison between OvO and OvR."""
    if not results or 'all_results_sorted' not in results:
        return

    all_results = results['all_results_sorted']

    # Separate by strategy
    ovo = [r for r in all_results if r.get('strategy') == 'OvO']
    ovr = [r for r in all_results if r.get('strategy') == 'OvR']

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # OvO Accuracy
    if ovo:
        kernels = list(set([r.get('kernel', 'N/A') for r in ovo]))
        x = np.arange(len(kernels))
        width = 0.35

        for i, cw in enumerate(['None', 'balanced']):
            accs = []
            for k in kernels:
                matching = [r for r in ovo if r.get('kernel') == k and r.get('class_weight') == cw]
                if matching:
                    accs.append(matching[0].get('accuracy_mean', 0))
                else:
                    accs.append(0)
            bars = axes[0].bar(x + (i-0.5)*width, accs, width, label=f'class_weight={cw}')
            annotate_bar_values(axes[0], bars, accs)

        axes[0].set_xlabel('Kernel')
        axes[0].set_ylabel('Accuracy')
        axes[0].set_title('OvO Strategy - Accuracy by Kernel')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(kernels)
        axes[0].legend()
        axes[0].set_ylim(0.7, 1.0)

    # OvR Accuracy
    if ovr:
        kernels = list(set([r.get('kernel', 'N/A') for r in ovr]))
        x = np.arange(len(kernels))
        width = 0.35

        for i, cw in enumerate(['None', 'balanced']):
            accs = []
            for k in kernels:
                matching = [r for r in ovr if r.get('kernel') == k and r.get('class_weight') == cw]
                if matching:
                    accs.append(matching[0].get('accuracy_mean', 0))
                else:
                    accs.append(0)
            bars = axes[1].bar(x + (i-0.5)*width, accs, width, label=f'class_weight={cw}')
            annotate_bar_values(axes[1], bars, accs)

        axes[1].set_xlabel('Kernel')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('OvR Strategy - Accuracy by Kernel')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(kernels)
        axes[1].legend()
        axes[1].set_ylim(0.7, 1.0)

    for _bar in plt.gca().patches:
        _h = _bar.get_height()
        if np.isfinite(_h) and _h != 0:
            plt.gca().annotate(
                f"{_h:.2%}" if abs(_h) <= 1 else f"{_h:.2f}",
                (_bar.get_x() + _bar.get_width()/2, _h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=8,
            )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'accuracy_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVE] accuracy_comparison.png")


def plot_f1_comparison(results):
    """Plot F1-score comparison."""
    if not results or 'all_results_sorted' not in results:
        return

    all_results = results['all_results_sorted']

    # Get top configurations
    top_ovo = sorted([r for r in all_results if r.get('strategy') == 'OvO'],
                      key=lambda x: x.get('f1_macro_mean', 0), reverse=True)[:5]
    top_ovr = sorted([r for r in all_results if r.get('strategy') == 'OvR'],
                      key=lambda x: x.get('f1_macro_mean', 0), reverse=True)[:5]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # OvO Top 5
    labels = [f"{r.get('kernel', '')} C={r.get('C', '')}" for r in top_ovo]
    f1_scores = [r.get('f1_macro_mean', 0) for r in top_ovo]
    f1_std = [r.get('f1_macro_std', 0) for r in top_ovo]

    axes[0].barh(labels, f1_scores, xerr=f1_std, capsize=5, color='steelblue')
    axes[0].set_xlabel('F1-Macro Score')
    axes[0].set_title('Top 5 OvO Configurations')
    axes[0].set_xlim(0.5, 1.0)
    for i, v in enumerate(f1_scores):
        axes[0].text(v + 0.01, i, f'{v:.2%}', va='center')

    # OvR Top 5
    labels = [f"{r.get('kernel', '')} C={r.get('C', '')}" for r in top_ovr]
    f1_scores = [r.get('f1_macro_mean', 0) for r in top_ovr]
    f1_std = [r.get('f1_macro_std', 0) for r in top_ovr]

    axes[1].barh(labels, f1_scores, xerr=f1_std, capsize=5, color='darkorange')
    axes[1].set_xlabel('F1-Macro Score')
    axes[1].set_title('Top 5 OvR Configurations')
    axes[1].set_xlim(0.5, 1.0)
    for i, v in enumerate(f1_scores):
        axes[1].text(v + 0.01, i, f'{v:.2%}', va='center')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'f1_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVE] f1_comparison.png")


def plot_neutral_class_performance(results):
    """Plot Neutral class performance comparison."""
    if not results or 'neutral_results' not in results:
        return

    neutral = results['neutral_results']

    fig, ax = plt.subplots(figsize=(12, 6))

    strategies = ['OvO', 'OvR']
    kernels = ['linear', 'rbf']
    x = np.arange(len(kernels))
    width = 0.25

    metrics = ['Neutral_precision', 'Neutral_recall', 'Neutral_f1']
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    labels = ['Precision', 'Recall', 'F1-Score']

    for i, (metric, color, label) in enumerate(zip(metrics, colors, labels)):
        values = []
        for k in kernels:
            # Average across C and class_weight
            matching = [r for r in neutral if r.get('kernel') == k]
            if matching:
                avg = np.mean([r.get(metric, 0) for r in matching])
                values.append(avg)
            else:
                values.append(0)

        offset = (i - 1) * width
        bars = ax.bar(x + offset, values, width, label=label, color=color, alpha=0.8)
        annotate_bar_values(ax, bars, values)

    ax.set_xlabel('Kernel')
    ax.set_ylabel('Score')
    ax.set_title('Neutral Class Performance by Strategy and Kernel')
    ax.set_xticks(x)
    ax.set_xticklabels(kernels)
    ax.legend()
    ax.set_ylim(0, 1.0)

    for _bar in plt.gca().patches:
        _h = _bar.get_height()
        if np.isfinite(_h) and _h != 0:
            plt.gca().annotate(
                f"{_h:.2%}" if abs(_h) <= 1 else f"{_h:.2f}",
                (_bar.get_x() + _bar.get_width()/2, _h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=8,
            )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'neutral_class_performance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVE] neutral_class_performance.png")


def plot_confusion_matrix(results):
    """Plot confusion matrices for best OvO and OvR."""
    if not results:
        return

    best_ovo = results.get('best_ovo')
    best_ovr = results.get('best_ovr')

    if not best_ovo and not best_ovr:
        return

    n = 2
    fig, axes = plt.subplots(1, n, figsize=(12, 5))

    classes = ['Positif', 'Netral', 'Negatif']

    if best_ovo and 'avg_confusion_matrix' in best_ovo:
        cm = np.array(best_ovo['avg_confusion_matrix'])
        # Normalize
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        im = axes[0].imshow(cm_norm, interpolation='nearest', cmap=plt.cm.Blues)
        axes[0].set_title(f"OvO: {best_ovo.get('kernel', '')} C={best_ovo.get('C', '')}\n"
                         f"F1={best_ovo.get('f1_macro_mean', 0):.4f}")
        axes[0].set_xticks(np.arange(3))
        axes[0].set_yticks(np.arange(3))
        axes[0].set_xticklabels(classes)
        axes[0].set_yticklabels(classes)
        axes[0].set_ylabel('True Label')
        axes[0].set_xlabel('Predicted Label')

        # Add text annotations
        for i in range(3):
            for j in range(3):
                text = axes[0].text(
                    j, i,
                    f'{cm_norm[i, j]:.2%}\n(n={cm[i, j]:.1f})',
                    ha="center", va="center",
                    fontweight="bold",
                    color="white" if cm_norm[i, j] > 0.5 else "black",
                )

    if best_ovr and 'avg_confusion_matrix' in best_ovr:
        cm = np.array(best_ovr['avg_confusion_matrix'])
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        im = axes[1].imshow(cm_norm, interpolation='nearest', cmap=plt.cm.Oranges)
        axes[1].set_title(f"OvR: {best_ovr.get('kernel', '')} C={best_ovr.get('C', '')}\n"
                         f"F1={best_ovr.get('f1_macro_mean', 0):.4f}")
        axes[1].set_xticks(np.arange(3))
        axes[1].set_yticks(np.arange(3))
        axes[1].set_xticklabels(classes)
        axes[1].set_yticklabels(classes)
        axes[1].set_ylabel('True Label')
        axes[1].set_xlabel('Predicted Label')

        for i in range(3):
            for j in range(3):
                text = axes[1].text(
                    j, i,
                    f'{cm_norm[i, j]:.2%}\n(n={cm[i, j]:.1f})',
                    ha="center", va="center",
                    fontweight="bold",
                    color="white" if cm_norm[i, j] > 0.5 else "black",
                )

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'confusion_matrix_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVE] confusion_matrix_comparison.png")


def plot_training_time(results):
    """Plot training time comparison."""
    if not results or 'all_results_sorted' not in results:
        return

    all_results = results['all_results_sorted']

    # Sample some results for visualization
    sample_size = min(30, len(all_results))
    sample = all_results[:sample_size]

    fig, ax = plt.subplots(figsize=(14, 6))

    labels = [f"{r.get('strategy', '')[:3]} {r.get('kernel', '')} C={r.get('C', '')}" for r in sample]
    times = [r.get('total_cv_time', 0) for r in sample]

    colors = ['steelblue' if r.get('strategy') == 'OvO' else 'darkorange' for r in sample]

    ax.barh(labels, times, color=colors)
    ax.set_xlabel('Training Time (seconds)')
    ax.set_title('Training Time Comparison: OvO vs OvR')

    for _bar in plt.gca().patches:
        _h = _bar.get_height()
        if np.isfinite(_h) and _h != 0:
            plt.gca().annotate(
                f"{_h:.2%}" if abs(_h) <= 1 else f"{_h:.2f}",
                (_bar.get_x() + _bar.get_width()/2, _h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=8,
            )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'training_time_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVE] training_time_comparison.png")


def plot_stability_analysis(results):
    """Plot stability (CV standard deviation) analysis."""
    if not results or 'all_results_sorted' not in results:
        return

    all_results = results['all_results_sorted']

    # Separate by strategy
    ovo = [r for r in all_results if r.get('strategy') == 'OvO']
    ovr = [r for r in all_results if r.get('strategy') == 'OvR']

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # OvO Stability
    if ovo:
        kernels = list(set([r.get('kernel', 'N/A') for r in ovo]))
        x = np.arange(len(kernels))
        width = 0.35

        for i, cw in enumerate(['None', 'balanced']):
            stds = []
            for k in kernels:
                matching = [r for r in ovo if r.get('kernel') == k and r.get('class_weight') == cw]
                if matching:
                    stds.append(matching[0].get('accuracy_std', 0))
                else:
                    stds.append(0)
            axes[0].bar(x + (i-0.5)*width, stds, width, label=f'class_weight={cw}')

        axes[0].set_xlabel('Kernel')
        axes[0].set_ylabel('CV Standard Deviation')
        axes[0].set_title('OvO - Model Stability (Lower is Better)')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(kernels)
        axes[0].legend()

    # OvR Stability
    if ovr:
        kernels = list(set([r.get('kernel', 'N/A') for r in ovr]))
        x = np.arange(len(kernels))
        width = 0.35

        for i, cw in enumerate(['None', 'balanced']):
            stds = []
            for k in kernels:
                matching = [r for r in ovr if r.get('kernel') == k and r.get('class_weight') == cw]
                if matching:
                    stds.append(matching[0].get('accuracy_std', 0))
                else:
                    stds.append(0)
            axes[1].bar(x + (i-0.5)*width, stds, width, label=f'class_weight={cw}')

        axes[1].set_xlabel('Kernel')
        axes[1].set_ylabel('CV Standard Deviation')
        axes[1].set_title('OvR - Model Stability (Lower is Better)')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(kernels)
        axes[1].legend()

    for _bar in plt.gca().patches:
        _h = _bar.get_height()
        if np.isfinite(_h) and _h != 0:
            plt.gca().annotate(
                f"{_h:.2%}" if abs(_h) <= 1 else f"{_h:.2f}",
                (_bar.get_x() + _bar.get_width()/2, _h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=8,
            )
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'stability_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVE] stability_analysis.png")


def plot_summary_dashboard(results):
    """Create a summary dashboard."""
    if not results:
        return

    fig = plt.figure(figsize=(20, 12))

    # Title
    fig.suptitle('OvO vs OvR Experiment Summary Dashboard', fontsize=16, fontweight='bold')

    # Get data
    all_results = results.get('all_results_sorted', [])
    best_ovo = results.get('best_ovo')
    best_ovr = results.get('best_ovr')
    neutral = results.get('neutral_results', [])

    # 1. Strategy Comparison
    ax1 = fig.add_subplot(2, 3, 1)
    strategies = ['OvO', 'OvR']
    avg_f1 = []
    for s in strategies:
        matching = [r for r in all_results if r.get('strategy') == s]
        if matching:
            avg_f1.append(np.mean([r.get('f1_macro_mean', 0) for r in matching]))
        else:
            avg_f1.append(0)
    bars1 = ax1.bar(strategies, avg_f1, color=['steelblue', 'darkorange'])
    annotate_bar_values(ax1, bars1, avg_f1)
    ax1.set_ylabel('Average F1-Macro')
    ax1.set_title('Strategy Comparison')
    ax1.set_ylim(0.7, 1.0)
    for i, v in enumerate(avg_f1):
        ax1.text(i, v + 0.01, f'{v:.4f}', ha='center')

    # 2. Best Configs Comparison
    ax2 = fig.add_subplot(2, 3, 2)
    if best_ovo and best_ovr:
        configs = [f"OvO\n{best_ovo.get('kernel', '')} C={best_ovo.get('C', '')}",
                  f"OvR\n{best_ovr.get('kernel', '')} C={best_ovr.get('C', '')}"]
        f1s = [best_ovo.get('f1_macro_mean', 0), best_ovr.get('f1_macro_mean', 0)]
        stds = [best_ovo.get('f1_macro_std', 0), best_ovr.get('f1_macro_std', 0)]
        bars2 = ax2.bar(configs, f1s, yerr=stds, capsize=5, color=['steelblue', 'darkorange'])
        annotate_bar_values(ax2, bars2, f1s)
        ax2.set_ylabel('F1-Macro')
        ax2.set_title('Best Configuration Comparison')
        ax2.set_ylim(0.7, 1.0)

    # 3. Kernel Performance
    ax3 = fig.add_subplot(2, 3, 3)
    kernels = ['linear', 'rbf', 'poly', 'sigmoid']
    ovo_f1 = []
    ovr_f1 = []
    for k in kernels:
        ovo_matching = [r for r in all_results if r.get('strategy') == 'OvO' and r.get('kernel') == k]
        ovr_matching = [r for r in all_results if r.get('strategy') == 'OvR' and r.get('kernel') == k]
        ovo_f1.append(np.mean([r.get('f1_macro_mean', 0) for r in ovo_matching]) if ovo_matching else 0)
        ovr_f1.append(np.mean([r.get('f1_macro_mean', 0) for r in ovr_matching]) if ovr_matching else 0)

    x = np.arange(len(kernels))
    width = 0.35
    bars3a = ax3.bar(x - width/2, ovo_f1, width, label='OvO', color='steelblue')

    annotate_bar_values(ax3, bars3a, ovo_f1)
    bars3b = ax3.bar(x + width/2, ovr_f1, width, label='OvR', color='darkorange')

    annotate_bar_values(ax3, bars3b, ovr_f1)
    ax3.set_xticks(x)
    ax3.set_xticklabels(kernels)
    ax3.set_ylabel('F1-Macro')
    ax3.set_title('Performance by Kernel')
    ax3.legend()
    ax3.set_ylim(0.5, 1.0)

    # 4. Neutral Class Performance
    ax4 = fig.add_subplot(2, 3, 4)
    if neutral:
        ovo_neutral = np.mean([r.get('Neutral_f1', 0) for r in neutral if r.get('strategy') == 'OvO'])
        ovr_neutral = np.mean([r.get('Neutral_f1', 0) for r in neutral if r.get('strategy') == 'OvR'])
        ax4.bar(['OvO', 'OvR'], [ovo_neutral, ovr_neutral], color=['steelblue', 'darkorange'])
        ax4.set_ylabel('F1-Score')
        ax4.set_title('Neutral Class Performance')
        ax4.set_ylim(0, 1.0)

    # 5. Training Time
    ax5 = fig.add_subplot(2, 3, 5)
    if all_results:
        avg_time_ovo = np.mean([r.get('total_cv_time', 0) for r in all_results if r.get('strategy') == 'OvO'])
        avg_time_ovr = np.mean([r.get('total_cv_time', 0) for r in all_results if r.get('strategy') == 'OvR'])
        ax5.bar(['OvO', 'OvR'], [avg_time_ovo, avg_time_ovr], color=['steelblue', 'darkorange'])
        ax5.set_ylabel('Time (seconds)')
        ax5.set_title('Average Training Time')

    # 6. Stability
    ax6 = fig.add_subplot(2, 3, 6)
    if all_results:
        avg_std_ovo = np.mean([r.get('accuracy_std', 0) for r in all_results if r.get('strategy') == 'OvO'])
        avg_std_ovr = np.mean([r.get('accuracy_std', 0) for r in all_results if r.get('strategy') == 'OvR'])
        ax6.bar(['OvO', 'OvR'], [avg_std_ovo, avg_std_ovr], color=['steelblue', 'darkorange'])
        ax6.set_ylabel('CV Std Dev')
        ax6.set_title('Model Stability (Lower is Better)')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'summary_dashboard.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVE] summary_dashboard.png")


def generate_report(results):
    """Generate text report."""
    if not results:
        return

    report = []
    report.append("=" * 80)
    report.append("OVO vs OVR EXPERIMENT REPORT")
    report.append("=" * 80)

    # Experiment info
    info = results.get('experiment_info', {})
    report.append(f"\nExperiment Configuration:")
    report.append(f"  Total Samples: {info.get('total_samples', 'N/A')}")
    report.append(f"  CV Folds: {info.get('cv_folds', 'N/A')}")
    report.append(f"  Total Experiments: {info.get('total_experiments', 'N/A')}")

    # Best configurations
    report.append("\n" + "-" * 40)
    report.append("BEST CONFIGURATIONS")
    report.append("-" * 40)

    best_ovo = results.get('best_ovo')
    best_ovr = results.get('best_ovr')

    if best_ovo:
        report.append(f"\nBest OvO Configuration:")
        report.append(f"  Kernel: {best_ovo.get('kernel', 'N/A')}")
        report.append(f"  C: {best_ovo.get('C', 'N/A')}")
        report.append(f"  Class Weight: {best_ovo.get('class_weight', 'N/A')}")
        report.append(f"  Accuracy: {best_ovo.get('accuracy_mean', 0):.4f} +/- {best_ovo.get('accuracy_std', 0):.4f}")
        report.append(f"  F1-Macro: {best_ovo.get('f1_macro_mean', 0):.4f} +/- {best_ovo.get('f1_macro_std', 0):.4f}")
        report.append(f"  Training Time: {best_ovo.get('total_cv_time', 0):.2f}s")

    if best_ovr:
        report.append(f"\nBest OvR Configuration:")
        report.append(f"  Kernel: {best_ovr.get('kernel', 'N/A')}")
        report.append(f"  C: {best_ovr.get('C', 'N/A')}")
        report.append(f"  Class Weight: {best_ovr.get('class_weight', 'N/A')}")
        report.append(f"  Accuracy: {best_ovr.get('accuracy_mean', 0):.4f} +/- {best_ovr.get('accuracy_std', 0):.4f}")
        report.append(f"  F1-Macro: {best_ovr.get('f1_macro_mean', 0):.4f} +/- {best_ovr.get('f1_macro_std', 0):.4f}")
        report.append(f"  Training Time: {best_ovr.get('total_cv_time', 0):.2f}s")

    # Comparison
    report.append("\n" + "-" * 40)
    report.append("COMPARISON ANALYSIS")
    report.append("-" * 40)

    if best_ovo and best_ovr:
        acc_diff = best_ovo.get('accuracy_mean', 0) - best_ovr.get('accuracy_mean', 0)
        f1_diff = best_ovo.get('f1_macro_mean', 0) - best_ovr.get('f1_macro_mean', 0)
        time_diff = best_ovo.get('total_cv_time', 0) - best_ovr.get('total_cv_time', 0)

        report.append(f"\nOvO vs OvR (Positive = OvO better):")
        report.append(f"  Accuracy Difference: {acc_diff:+.4f}")
        report.append(f"  F1-Macro Difference: {f1_diff:+.4f}")
        report.append(f"  Training Time Difference: {time_diff:+.2f}s")

        if acc_diff > 0:
            report.append(f"\nConclusion: OvO performs better than OvR")
        elif acc_diff < 0:
            report.append(f"\nConclusion: OvR performs better than OvO")
        else:
            report.append(f"\nConclusion: Both strategies perform equally")

    # Neutral class
    neutral = results.get('neutral_results', [])
    if neutral:
        report.append("\n" + "-" * 40)
        report.append("NEUTRAL CLASS ANALYSIS")
        report.append("-" * 40)

        for strategy in ['OvO', 'OvR']:
            matching = [r for r in neutral if r.get('strategy') == strategy]
            if matching:
                avg_f1 = np.mean([r.get('Neutral_f1', 0) for r in matching])
                report.append(f"\n{strategy}:")
                report.append(f"  Average Neutral F1: {avg_f1:.4f}")

    # Overfitting analysis
    report.append("\n" + "-" * 40)
    report.append("OVERFITTING ANALYSIS")
    report.append("-" * 40)

    all_results = results.get('all_results_sorted', [])
    for name, best in [('OvO', best_ovo), ('OvR', best_ovr)]:
        if best:
            stability = best.get('accuracy_std', 0)
            if stability < 0.01:
                status = "STABLE (low variance)"
            elif stability < 0.03:
                status = "MODERATE (acceptable variance)"
            else:
                status = "UNSTABLE (high variance)"

            report.append(f"\n{name}: {status}")
            report.append(f"  CV Std Dev: {stability:.4f}")

    report_text = "\n".join(report)

    # Save report
    report_path = OUTPUT_DIR / "experiment_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f"[SAVE] experiment_report.txt")

    return report_text


def main():
    print("[VISUALIZATION] OvO vs OvR Experiment Results")
    print("=" * 60)

    results = load_results()

    if not results:
        print("[ERROR] No results found. Run experiment first:")
        print("  python scripts/experiments/experiment_6_ovo_ovr.py")
        return

    print(f"[INFO] Loaded results from {OUTPUT_DIR}")

    # Generate visualizations
    print("\n[GENERATING] Visualizations...")
    plot_accuracy_comparison(results)
    plot_f1_comparison(results)
    plot_neutral_class_performance(results)
    plot_confusion_matrix(results)
    plot_training_time(results)
    plot_stability_analysis(results)
    plot_summary_dashboard(results)

    # Generate report
    print("\n[GENERATING] Report...")
    report = generate_report(results)
    print(report)

    print("\n" + "=" * 60)
    print("[COMPLETE] All visualizations and reports saved to:")
    print(f"  {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
