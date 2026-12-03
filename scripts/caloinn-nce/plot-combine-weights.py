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

def plot_weight_curve(scores, ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    color_palette = sns.color_palette("colorblind")
    bins = np.logspace(-5, 5, 1000)


    # s / (1-s) curve
    for i, (label, y_pred) in enumerate(scores.items()):

        weight = y_pred / (1 - y_pred)

        # Plot the weight curve as histogram 
        ax.hist(weight, bins=bins , color=color_palette[i],
                label=label, histtype="step", lw=4, density=False)

    return ax

def decorate_plot(ax):
    ax.set_ylabel("Count")
    ax.set_xlabel(r"$w(x)$")
    ax.set_xlim(1e-5, 1e3)
    ax.set_ylim(0.5, 8e4)
    ax.set_title("Estimated Density Ratio")
    ax.set_xscale("log")
    ax.set_yscale("log")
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

    score_dict = {}
    for key in config:

        score_arrays = read_scores(config[key]["scores_path"])
        y = score_arrays["y"]
        y_hat = score_arrays["y_hat"]
        label = config[key]['label']
        score_dict[key] = y_hat[y==label]
        print(f"Loaded {len(score_dict[key])} scores for {key} from {config[key]['scores_path']}")

    ax = None

    ax = plot_weight_curve(score_dict, ax=ax)
    decorate_plot(ax)

    plt.tight_layout()
    plt.savefig(f"{args.out_dir}/weight_curve.png")

if __name__ == "__main__":
    main()