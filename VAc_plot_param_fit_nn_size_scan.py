# [depends] %LIB%/utils.py
# [depends] VAc_param_fit_nn_size_scan.pickle

import sys, os
sys.path.append('lib/')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from utils import PickleTool

# master switch for figure titles: True adds the suptitle, False leaves the
# plot untitled (e.g. for paper figures).
title = False

color   = 'k'
figsize = (6, 5)
# (row label, column label, key)
panels = [('Training',   r'$r_{1}$', 'rmse_r1'),
          ('Training',   r'$r_{2}$', 'rmse_r2'),
          ('Validation', r'$r_{1}$', 'rmse_r1_val'),
          ('Validation', r'$r_{2}$', 'rmse_r2_val')]
# concentration-fit page: (panel title, key)
figsize_conc = (6, 2.8)
conc_panels  = [('Training', 'rmse_meas'), ('Validation', 'rmse_val')]
# profit-loss page
figsize_pl   = (8, 2.8)
PL_LINTHRESH = 0.1         # %, linear range of the symlog y-axis
# history pages: (panel title, [(line label, history column, color)])
figsize_hist = (7, 3)
hist_panels = [('Training',   [(r'$r_{1}$', 'rmse_r1',     'tab:blue'),
                               (r'$r_{2}$', 'rmse_r2',     'tab:red')]),
               ('Validation', [(r'$r_{1}$', 'rmse_r1_val', 'tab:blue'),
                               (r'$r_{2}$', 'rmse_r2_val', 'tab:red')])]
file_base = os.path.basename(__file__).replace('.py', '')

data    = PickleTool.load('VAc_param_fit_nn_size_scan.pickle', 'read')
results = data['results']
widths  = sorted(results)
params  = [results[w]['nn_param_count'] for w in widths]

with PdfPages(f'{file_base}.pdf') as pdf:
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=True, sharey=True)
    if title:
        fig.suptitle(f'NN size scan — case: {data["case_type"]}')
    for ax, (row, rlabel, key) in zip(axes.ravel(), panels):
        ax.plot(widths, [results[w][key] for w in widths], 'o-', color=color,
                ms=4, lw=1)
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.set_xticks(widths)
        ax.set_xticklabels([str(w) for w in widths])
        ax.text(0.94, 0.94, rlabel, transform=ax.transAxes, va='top', ha='right')
    for ax, row in zip(axes[:, 0], ['Training', 'Validation']):
        ax.set_ylabel(f'{row} RMSE (\%)')
    for ax in axes[1, :]:
        ax.set_xlabel(r'hidden width $h$')
    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # --- concentration fit vs width: rmse_meas | rmse_val ---
    fig, axes = plt.subplots(1, 2, figsize=figsize_conc, sharex=True, sharey=True)
    if title:
        fig.suptitle(f'NN size scan, concentration fit — case: {data["case_type"]}')
    for j, (ax, (ptitle, key)) in enumerate(zip(axes, conc_panels)):
        ax.plot(widths, [results[w].get(key, np.nan) for w in widths], 'o-',
                color=color, ms=4, lw=1)
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')
        ax.set_xticks(widths)
        ax.set_xticklabels([str(w) for w in widths])
        ax.set_title(ptitle, fontsize=10)
        ax.set_xlabel(r'hidden width $h$')
        if j == 0:   # left panel only; the right panel shares the y-axis
            ax.set_ylabel('Concentration RMSE')
    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    # --- RTO profit loss vs width, one panel per starting guess (seed) ---
    if all('rto_profit_loss' in results[w] for w in widths):
        pl = np.array([np.asarray(results[w]['rto_profit_loss'], dtype=float)
                       for w in widths])                 # (n_width, n_seed), %
        n_seed = pl.shape[1]
        fig, axes = plt.subplots(1, n_seed, figsize=figsize_pl,
                                 sharex=True, sharey=True, squeeze=False)
        if title:
            fig.suptitle(f'NN size scan, RTO profit loss — case: {data["case_type"]}')
        for k, ax in enumerate(axes[0]):
            ax.plot(widths, pl[:, k], 'o-', color=color, ms=4, lw=1)
            ax.axhline(0., color='gray', lw=0.8, ls='--')   # the plant optimum
            ax.set_xscale('log', base=2)
            ax.set_yscale('symlog', linthresh=PL_LINTHRESH)
            ax.set_xticks(widths)
            ax.set_xticklabels([str(w) for w in widths])
            ax.set_title(f'seed {k + 1}', fontsize=10)
            ax.set_xlabel(r'hidden width $h$')
            if k == 0:   # left panel only; the others share the y-axis
                ax.set_ylabel('Profit loss (\\%)')
        plt.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    # --- training history, one page per width ---
    def hist_col(w, name):
        """Column `name` of width w's history (columns in history_cols)."""
        return results[w]['history'][:, results[w]['history_cols'].index(name)]

    # shared ranges over every width so the pages compare directly
    rmse_cols = [c for _, lines in hist_panels for _, c, _ in lines]
    all_rmse  = np.concatenate([hist_col(w, c) for w in widths for c in rmse_cols])
    ylim = [all_rmse.min() / 1.5, all_rmse.max() * 1.5]
    xlim = [0, max(hist_col(w, 'lbfgs_steps').max() for w in widths) / 1e3]

    for w, p in zip(widths, params):
        steps = hist_col(w, 'lbfgs_steps') / 1e3   # thousands, for readable ticks
        fig, axes = plt.subplots(1, 2, figsize=figsize_hist, sharex=True, sharey=True)
        if title:
            fig.suptitle(f'Training history — h = {w} ({p} parameters)')
        for j, (ax, (ptitle, lines)) in enumerate(zip(axes, hist_panels)):
            for llabel, col, lcolor in lines:
                ax.plot(steps, hist_col(w, col), color=lcolor, lw=1.2, label=llabel)
            ax.set_yscale('log')
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_title(ptitle, fontsize=10)
            ax.set_xlabel(r'LBFGS steps ($\times 10^3$)')
            if j == 0:   # left panel only; the right panel shares the y-axis
                ax.set_ylabel('RMSE (\\%)')
                ax.legend(fontsize=8)
                ax.text(0.94, 0.94, f'$h = {w}$', transform=ax.transAxes,
                        va='top', ha='right')
        plt.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

print(' width | params | rmse r1, r2 (train) | rmse r1, r2 (val) | rmse_meas rmse_val | profit loss % per seed')
for w, p in zip(widths, params):
    r = results[w]
    print(f' {w:5d} | {p:6d} | {r["rmse_r1"]:7.3f} {r["rmse_r2"]:7.3f} % | '
          f'{r["rmse_r1_val"]:7.3f} {r["rmse_r2_val"]:7.3f} % | '
          f'{r.get("rmse_meas", np.nan):.5f} {r.get("rmse_val", np.nan):.5f} | '
          + ' '.join(f'{v:8.4f}' for v in r.get('rto_profit_loss', [])))
