"""
Reproduces the bias-variance K-selection figure for the WD source-selection
criterion (Domain-Adapted Power Curve paper).

Input:  a matching_weighted_ks*.csv file, one row per target turbine, columns
        'target' plus 'score_1' ... 'score_m' holding the WD distance to each
        candidate source turbine, ALREADY SORTED ascending within each row
        (i.e. score_1 is the closest donor, score_m the farthest).

Method: for each target, and for K = 1 .. m,
            Bias(K) = mean of the K smallest distances
            Var(K)  = 1 / K                          (ensemble-averaging variance)
        Bias(K) is rescaled onto Var's own range [1/m, 1] (no free parameter).
        The Bias and Var curves are averaged across all target turbines first,
        then J(K) = mean_Var(K) + mean_Bias_scaled(K) is minimized over K.

Output: curve_avg.pdf -- J(K), its two components, averaged over all target
        turbines in the input file, with the minimizing K marked.

Usage:  python k_selection_plot.py matching_weighted_ks.csv curve_avg.pdf
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_matching(path):
    df = pd.read_csv(path)
    score_cols = [c for c in df.columns if c.startswith('score')]
    return df[score_cols].values  # shape (n_targets, m), ascending sorted per row


def bias_var_curves(d):
    """d: 1-D array of sorted distances (closest first) for one target."""
    m = len(d)
    Ks = np.arange(1, m + 1)
    bias = np.array([d[:k].mean() for k in Ks])
    var = 1.0 / Ks
    lo, hi = 1.0 / m, 1.0
    bias_scaled = lo + (bias - bias.min()) / (bias.max() - bias.min()) * (hi - lo)
    J = var + bias_scaled
    return Ks, bias_scaled, var, J


def make_plot(mat, out_path, k_show=20, title='Bias-variance K selection'):
    all_bias = np.zeros((len(mat), k_show))
    all_var = np.zeros((len(mat), k_show))
    all_J = np.zeros((len(mat), k_show))
    for i, row in enumerate(mat):
        Ks, bias_scaled, var, J = bias_var_curves(row)
        all_bias[i] = bias_scaled[:k_show]
        all_var[i] = var[:k_show]
        all_J[i] = J[:k_show]

    mean_bias = all_bias.mean(axis=0)
    mean_var = all_var.mean(axis=0)
    mean_J = all_J.mean(axis=0)
    Ks_show = np.arange(1, k_show + 1)
    kstar = int(Ks_show[np.argmin(mean_J)])

    plt.rcParams.update({'font.size': 13, 'font.family': 'serif'})
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(Ks_show, mean_bias, color='#C0392B', lw=2.5, marker='o', ms=4,
            label=r'mean Bias$_{\mathrm{scaled}}(K)$')
    ax.plot(Ks_show, mean_var, color='#2E86C1', lw=2.5, marker='o', ms=4,
            label=r'mean Var$(K)=1/K$')
    ax.plot(Ks_show, mean_J, color='#28B463', lw=3, marker='o', ms=5,
            label=r'mean $J(K)$')
    ax.axvline(kstar, color='gray', ls='--', lw=1.2)
    ax.plot([kstar], [mean_J[kstar - 1]], marker='*', ms=18, color='#28B463',
            markeredgecolor='black', zorder=5)
    ax.annotate(f'minimum at $K={kstar}$', xy=(kstar, mean_J[kstar - 1]),
                xytext=(kstar + 3, mean_J[kstar - 1] + 0.2), fontsize=12,
                arrowprops=dict(arrowstyle='->', color='gray'))
    ax.set_xlabel('$K$ (number of source turbines)')
    ax.set_ylabel('scaled value')
    ax.set_xlim(0.5, k_show + 0.5)
    ax.set_xticks(range(1, k_show + 1, 2))
    ax.legend(loc='upper right', frameon=False, fontsize=11)
    ax.set_title(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_path)
    fig.savefig(out_path.replace('.pdf', '.png'), dpi=200)
    return kstar


if __name__ == '__main__':
    in_csv = sys.argv[1] if len(sys.argv) > 1 else 'matching_weighted_ks.csv'
    out_pdf = sys.argv[2] if len(sys.argv) > 2 else 'curve_avg.pdf'

    mat = load_matching(in_csv)
    kstar = make_plot(mat, out_pdf, k_show=20,
                       title='Selection of optimal K')
    print(f'Saved {out_pdf} (and .png). Minimizing K = {kstar}')
