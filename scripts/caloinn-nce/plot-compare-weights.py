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

def plot_weight_curve(y_true, y_pred, plot_quantiles=False, label=None, ax=None, plot_reweight=True, positive_label="GEANT4", negative_label="CaloINN"):
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))

    # s / (1-s) curve
    weight = y_pred / (1 - y_pred)

    bins = np.logspace(-5, 5, 1000)

    color_palette = sns.color_palette("colorblind")

    # Plot the weight curve as histogram 
    ax.hist(weight[y_true == 0], bins=bins , color=color_palette[0],
             label=negative_label, histtype="step", lw=4, density=False)
    ax.hist(weight[y_true == 1], bins=bins, color=color_palette[1],
             label=positive_label, histtype="step", alpha=1, lw=4, density=False)

    if plot_quantiles:
        gen_quantiles = np.quantile(weight[y_true == 0], [0.995])
        for q in gen_quantiles:
            ax.axvline(q, linestyle='--', color=color_palette[0], lw=3, label=rf"$\Phi^{{-1}}(99.5\%)$")
            print(f"99.5% quantile for {negative_label}: {q:.4f}")
        truth_quantiles = np.quantile(weight[y_true == 1], [0.001])
        for q in truth_quantiles:
            ax.axvline(q, linestyle='--', color=color_palette[1], lw=3, label=rf"$\Phi^{{-1}}(0.1\%)$")
            print(f"0.1% quantile for {positive_label}: {q:.4f}")

    negative_hist = np.histogram(weight[y_true == 0], bins=bins, density=False)[0]
    weights = (bins[1:] + bins[:-1]) / 2
    if plot_reweight:
        ax.plot(bins[:-1], negative_hist * weights, "--", lw=3, alpha=0.9, label="CaloINN\nReweighted", color=color_palette[2])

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
    args.add_argument("--plot-quantiles", action="store_true", help="Whether to plot quantiles.")
    args.add_argument("--plot-reweight", action="store_true", help="Whether to plot reweighted histogram.")
    args.add_argument("--positive-label", default="GEANT4", help="Label for the positive class.")
    args.add_argument("--negative-label", default="CaloINN", help="Label for the negative class.")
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
        ax = plot_weight_curve(scores['y'], scores['y_hat'], label=key, ax=ax, plot_quantiles=args.plot_quantiles, plot_reweight=args.plot_reweight, positive_label=args.positive_label, negative_label=args.negative_label)
    decorate_plot(ax)

    plt.tight_layout()
    plt.savefig(f"{args.out_dir}/weight_curve.png")

if __name__ == "__main__":
    main()