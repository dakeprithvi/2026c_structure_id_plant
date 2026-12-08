# [depends] %LIB%/utils.py
# [depends] %LIB%/config.py
# [depends] VAc_collect_param_fit_extract_rates.pickle
# [depends] VAc_meas.pickle
#
# Plots for the rate-extraction lam scan (vac_extract_rates_lam.job).
# For each (noise, lam) run, two pages:
#   1. training fit: measurements (red) vs the ODE solved with the extracted
#      rates, over the first n_show step responses only for visualization
#   2. training rate parity: extracted vs true r1 and r2 (all training points)
# and final Pareto-curve pages, fitting_loss_conc vs fitting_loss_reg, one page
# per noise case with each point tagged by its kappa (kappa <= kappa_max only).
# The last page is the paper parity figure, a 1 x 4 row of extracted vs true
# rates: (a) r1, (b) r2 noise-free (kappa = 1e-4); (c) r1, (d) r2 noisy (kappa = 1).
# lam in the pickles and job files is kappa of the paper.

import sys, os
sys.path.append('lib/')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from utils import PickleTool
from config import labels, get_label
os.makedirs('plots', exist_ok=True)

# master switch for figure titles: True adds the suptitle to every page, False
# leaves the plots untitled (e.g. for paper figures).
title = False

# ── constants ─────────────────────────────────────────────────────────────────
color_meas  = 'r'
color_model = 'blue'
noise_color = {'nonoise': 'blue', 'noise': 'darkorange'}
figsize_fit    = (8, 3)
figsize_parity = (6, 3)
figsize_pareto = (3.5, 3)
kappa_max = 1000.  # largest kappa shown on the Pareto-curve pages
# (noise tag, kappa, color) of the extraction runs used by rextract and
# rextract_noise; colors match paper_color in VAc_plot_train_val_param_fit_nn_extract_rates.py
paper_runs = [('nonoise', 1e-4, 'deeppink'), ('noise', 1.0, 'goldenrod')]

plot_c = ['cEe', 'cEa', 'cA', 'cW', 'cV', 'cO', 'cC']   # column order of meas
rates  = [('r1', r'$r_{1}$'), ('r2', r'$r_{2}$')]
pcat   = 385.     # rates are per catalyst mass; scale as in the nn parity plots
n_show = 10        # step responses shown on the training-fit page
file_base = os.path.basename(__file__).replace('.py', '')


def rate_opt(data_meas, case, rk):
    """Plant rate r1 or r2 at the economic optimum, in the parity-plot scale."""
    return np.ravel(data_meas[case]['opti_conc'][rk])[-1] * pcat


# r1/r2 parity-axis limits copied from VAc_plot_train_val_param_nn.py
# (plant_rate_lims['test']) so these panels match the NN parity plots
lims_by_rate = {'r1': [-0.860755399379108, 4.081780186685006],
                'r2': [-0.03863877187955254, 0.8300522986449541]}


# ── pages ─────────────────────────────────────────────────────────────────────
def plot_train_page(pdf, d, page_title):
    """Training fit: measurements in red, the extracted-rate ODE solve in blue,
    over the first n_show step responses (each rate_batch row is one)."""
    n    = n_show * np.asarray(d['rate_batch']).shape[1]
    t    = np.asarray(d['meas_t'])[:n] / 3600
    meas = np.asarray(d['meas'])[:n]
    pred = np.asarray(d['meas_pred'])[:n]
    fig = plt.figure(figsize=figsize_fit)
    if title:
        fig.suptitle(page_title, fontsize=9)
    for i, key in enumerate(plot_c):
        ax = fig.add_subplot(2, 4, i + 1)
        ax.plot(t, meas[:, i], color_meas, lw=0.8, label='meas')
        ax.plot(t, pred[:, i], color=color_model, lw=1.0, label='fit')
        ax.set_ylabel(get_label(key, labels))
        if i >= 3:
            ax.set_xlabel(r'$t$ (hr)')
        if i == 0:
            ax.legend(fontsize=7)
    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def plot_parity_page(pdf, data_meas, case, d, color, page_title, lims_by_rate):
    """Training rate parity, extracted vs true, on the shared r1/r2 limits."""
    fig = plt.figure(figsize=figsize_parity)
    if title:
        fig.suptitle(page_title, fontsize=9)
    for i, (rk, rlabel) in enumerate(rates):
        x = np.asarray(d[f'{rk}_meas']) * pcat
        y = np.asarray(d[f'{rk}_pred']) * pcat
        r_opt = rate_opt(data_meas, case, rk)
        lims  = lims_by_rate[rk]
        ax = fig.add_subplot(1, 2, i + 1)
        ax.scatter(x, y, color=color, s=3, alpha=0.4, rasterized=True)
        ax.plot(lims, lims, 'k--', lw=1)
        ax.axvline(x=r_opt, color='gray', lw=0.8)
        ax.text(r_opt + 0.03, 0.03, rf' $x = r_{{{i + 1}}}^\star$',
                transform=ax.get_xaxis_transform(),
                va='bottom', ha='left', fontsize=8, color='k')
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect('equal', adjustable='box')
        ax.set_title(f'{rlabel}  (rmse {float(d[f"rmse_{rk}"]):.2f}\%)', fontsize=9)
        ax.set_xlabel('Truth')
        if i == 0:
            ax.set_ylabel('Extracted')
    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def plot_pareto_page(pdf, case, noise, runs):
    """Pareto curve for one noise case: mean concentration-fit loss vs mean
    regularization loss over the step responses, log-log, points tagged by
    kappa, for kappa <= kappa_max only."""
    fig, ax = plt.subplots(figsize=figsize_pareto)
    if title:
        fig.suptitle(f'Pareto curve — case: {case} | {noise}', fontsize=9)
    kappas = [k for k in sorted(runs) if k <= kappa_max]
    x = [float(runs[k]['fitting_loss_reg'])  for k in kappas]
    y = [float(runs[k]['fitting_loss_conc']) for k in kappas]
    color = noise_color.get(noise, 'k')
    ax.plot(x, y, 'o-', color=color, ms=4, lw=1)
    for k, xi, yi in zip(kappas, x, y):
        ax.annotate(rf'$\kappa={k:g}$', (xi, yi), textcoords='offset points',
                    xytext=(4, 2), fontsize=6, color=color)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('fitting_loss_reg')
    ax.set_ylabel('fitting_loss_conc')
    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def plot_paper_parity_page(pdf, data_meas, case, by_noise, page_title):
    """Paper parity figure: a 1 x 4 row of panels (a)-(d), r_1 and r_2 for each
    paper run in paper_runs in turn, i.e. (a) r_1, (b) r_2 noise-free and
    (c) r_1, (d) r_2 noisy, extracted vs true on the shared r1/r2 limits."""
    panels = [(noise, lam, color, i, rk, rlabel) for noise, lam, color in paper_runs
              for i, (rk, rlabel) in enumerate(rates)]
    fig = plt.figure(figsize=(2 * len(panels), 2.4))
    if title:
        fig.suptitle(page_title, fontsize=9)
    for p, (noise, lam, color, i, rk, rlabel) in enumerate(panels):
        d  = by_noise[noise][lam]
        ax = fig.add_subplot(1, len(panels), p + 1)
        ax.set_title(f'({chr(ord("a") + p)})')
        x = np.asarray(d[f'{rk}_meas']) * pcat
        y = np.asarray(d[f'{rk}_pred']) * pcat
        r_opt = rate_opt(data_meas, case, rk)
        lims  = lims_by_rate[rk]
        ax.scatter(x, y, color=color, s=3, alpha=0.4, rasterized=True)
        ax.plot(lims, lims, 'k--', lw=1)
        ax.axvline(x=r_opt, color='gray', ls='-', lw=0.8)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('Truth')
        if p == 0:   # first panel only: shared y-axis label
            ax.set_ylabel('Extracted')
        # every panel: which rate it is, and the plant rate at the optimum
        ax.text(0.03, 0.94, rlabel, transform=ax.transAxes, va='top', ha='left')
        ax.text(r_opt + 0.03, 0.03, rf' $x = r_{{{i + 1}}}^\star$',
                transform=ax.get_xaxis_transform(),
                va='bottom', ha='left', fontsize=8, color='k')
    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


# ── main ──────────────────────────────────────────────────────────────────────
data_meas = PickleTool.load('VAc_meas.pickle', 'read')

# merged[case][noise][lam] from VAc_collect_param_fit_extract_rates.py
merged = PickleTool.load('VAc_collect_param_fit_extract_rates.pickle', 'read')
noise_order = ['nonoise', 'noise']

with PdfPages(f'{file_base}.pdf') as pdf:
    for case in sorted(merged):
        if case not in data_meas:
            print(f'  WARNING: no measurement data for {case!r} in VAc_meas.pickle — skipping')
            continue
        by_noise = {n: merged[case][n] for n in noise_order if n in merged[case]}

        for noise, runs in by_noise.items():
            for lam in sorted(runs):
                d = runs[lam]
                base_title = f'case: {case} | {noise} | kappa = {lam:g}'
                print(f'  Plotting {base_title}')
                plot_train_page(pdf, d, f'Training fit — {base_title}')
                plot_parity_page(pdf, data_meas, case, d, noise_color[noise],
                                 f'Training rate parity — {base_title}', lims_by_rate)

        for noise, runs in by_noise.items():
            plot_pareto_page(pdf, case, noise, runs)

        if all(lam in by_noise.get(noise, {}) for noise, lam, _ in paper_runs):
            plot_paper_parity_page(pdf, data_meas, case, by_noise,
                                   f'Training rate parity, paper runs — case: {case}')
        else:
            print(f'  skip paper parity page for {case}: missing run in {paper_runs}')

# summary table over the scan
print('\nRate-extraction summary:')
print(f'  {"case":6s} {"noise":8s} {"kappa":>8s}  {"rmse_meas":>10s}  {"rmse_r1 %":>9s}  '
      f'{"rmse_r2 %":>9s}  {"loss_conc":>10s}  {"loss_reg":>10s}  {"ok":>7s}')
for case in sorted(merged):
    for noise in [n for n in noise_order if n in merged[case]]:
        for lam in sorted(merged[case][noise]):
            d = merged[case][noise][lam]
            ok = np.asarray(d['success_batch'])
            print(f'  {case:6s} {noise:8s} {lam:8g}  {float(d["rmse_meas"]):10.4g}  '
                  f'{float(d["rmse_r1"]):9.2f}  {float(d["rmse_r2"]):9.2f}  '
                  f'{float(d["fitting_loss_conc"]):10.3g}  {float(d["fitting_loss_reg"]):10.3g}  '
                  f'{int(ok.sum()):3d}/{ok.size:<3d}')
