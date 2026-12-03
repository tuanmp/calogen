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

def mann_whitney_test(x, y):

    from scipy.stats import mannwhitneyu

    stat, p_value = mannwhitneyu(x, y, alternative='two-sided')

    return stat, p_value

def ks_test(x, y):
    
    from scipy.stats import ks_2samp

    stat, p_value = ks_2samp(x, y, alternative='two-sided', method='auto')

    return stat, p_value

def t_test(x, y):

    from scipy.stats import ttest_ind

    stat, p_value = ttest_ind(x, y, equal_var=False)

    return stat, p_value

def wilcoxon_signed_rank_test(x, y):

    from scipy.stats import wilcoxon

    stat, p_value = wilcoxon(x, y)

    return stat, p_value


def sanity_check(x):

    idx = np.random.permutation(len(x))
    x_shuffled = x[idx]
    x, y = x_shuffled[:len(x)//2], x_shuffled[len(x)//2:]

    stat, p_value = mann_whitney_test(x, y)
    print(f"\nSanity check (Mann-Whitney U test) on shuffled data: statistic={stat}, p-value={p_value}\n")

    stat, p_value = ks_test(x, y)
    print(f"\nSanity check (Kolmogorov-Smirnov test) on shuffled data: statistic={stat}, p-value={p_value}\n")

    stat, p_value = t_test(x, y)
    print(f"\nSanity check (Student's t-test) on shuffled data: statistic={stat}, p-value={p_value}\n")


def main():
    from argparse import ArgumentParser
    args = ArgumentParser(description="Plot score histograms and calibration curves.")
    args.add_argument("--config", required=True, help="Path to the scores.npz file.")
    # args.add_argument("--out-dir", required=True, help="Output directory for plots.")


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

    # Perform two-sample tests
    x, y = score_dict.values()

    print(x, y)

    x = x / (1-x)
    y = y / (1-y)

    sanity_check(x)

    # Mann-Whitney U test
    stat, p_value = mann_whitney_test(x, y)
    print(f"\nMann-Whitney U test: statistic={stat}, p-value={p_value}\n")

    # Kolmogorov-Smirnov test
    stat, p_value = ks_test(x, y)
    print(f"\nKolmogorov-Smirnov test: statistic={stat}, p-value={p_value}\n")

    # Student's t-test
    stat, p_value = t_test(x, y)
    print(f"\nStudent's t-test: statistic={stat}, p-value={p_value}\n")

    # Wilcoxon signed-rank test
    stat, p_value = wilcoxon_signed_rank_test(x, y)
    print(f"\nWilcoxon signed-rank test: statistic={stat}, p-value={p_value}\n")

if __name__ == "__main__":
    main()