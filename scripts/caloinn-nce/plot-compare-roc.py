from typing import Any

import numpy as np
import seaborn as sns
import yaml
from matplotlib import pyplot as plt
from sklearn.metrics import auc, roc_curve

sns.set_theme('talk', style='whitegrid', palette='colorblind', font_scale=1.2)

def read_scores(score_file):
    """Read scores from a JSON file."""
    scores = np.load(score_file, allow_pickle=True)
    return scores

def plot_roc_curve(y_true, y_pred, label=None, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    # roc curve
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)

    # Plot the ROC curve
    ax.plot(fpr, tpr, label=label, lw=4)

    return ax

def decorate_plot(ax):
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.plot([0, 1], [0, 1], 'k--', label='Random Prediction')
    ax.legend()
    return ax


def main():
    from argparse import ArgumentParser
    args = ArgumentParser(description="Plot score histograms and calibration curves.")
    args.add_argument("--config", required=True, help="Path to the scores.npz file.")
    args.add_argument("--out-dir", required=True, help="Output directory for plots.")


    args = args.parse_args()

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    score_dict: dict[Any, Any] = {
        key: read_scores(config[key]) for key in config
    }

    print(score_dict)

    ax = None

    for key, scores in score_dict.items():
        ax = plot_roc_curve(scores['y'], scores['y_hat'], label=key, ax=ax)
        auc_val = auc(*roc_curve(scores['y'], scores['y_hat'])[:2])
        print(f"{key} AUC: {auc_val:.4f}")
    decorate_plot(ax)

    plt.tight_layout()
    plt.savefig(f"{args.out_dir}/roc_curve.png")

if __name__ == "__main__":
    main()