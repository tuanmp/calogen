from typing import Any

import numpy as np
import seaborn as sns
import yaml
from matplotlib import pyplot as plt

sns.set_theme('talk', style='whitegrid', palette='colorblind', font_scale=1.2)

def read_scores(score_file):
    """Read scores from a JSON file."""
    scores = np.load(score_file, allow_pickle=True)
    return scores

def plot_calibration_curve(y_true, y_pred, label=None, ax=None, bins=50):
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    # score histogram
    score_hist, _ = np.histogram(y_pred, bins=bins, range=(0, 1), density=False)
    true_score_hist, bin_edges = np.histogram(y_pred[y_true == 1], bins=bins, range=(0, 1), density=False)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # Calculate the calibration curve
    calibration_curve = true_score_hist / score_hist
    calibration_curve = np.nan_to_num(calibration_curve)  # Replace NaN with 0

    # Plot the calibration curve
    ax.plot(bin_centers, calibration_curve, marker='o', label=label)

    return ax

def decorate_plot(ax):
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Observed Frequency")
    ax.set_title("Calibration Curve")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.plot([0, 1], [0, 1], 'k--', label='Perfectly Calibrated')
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
        ax = plot_calibration_curve(scores['y'], scores['y_hat'], label=key, ax=ax)
    decorate_plot(ax)

    plt.tight_layout()
    plt.savefig(f"{args.out_dir}/calibration_curve.png")

if __name__ == "__main__":
    main()