# [depends] %LIB%/utils.py
# [depends] %LIB%/config.py
# [depends] VAc_collect_param_fit_nn_on_extract_rates.pickle
# [depends] VAc_collect_param_fit_extract_rates.pickle
# [depends] VAc_meas.pickle
# [depends] VAc_perturb_plant_extract_polish.pickle
#
# Plots for the two-step hybrid model (vac_extract_nn.job): NN rate heads
# trained on the extracted rates, 20 MC seeds per (noise, lam).
# For each (noise, lam) group:
#   1. training fit    : meas vs meas_pred (ensemble mean + CI band)
#   2. validation fit  : val  vs val_pred
#   3. parity, extracted rates: extracted r1/r2 (the training targets) vs the NN
#      rates, both at the reconciled states
#   4. parity, true rates: true vs NN r1/r2 on the training and validation states
#   5-7. the polished model (d['polished']: ODE-based fit warm-started from the
#        direct fit, noise case only): training fit, validation fit and parity
#        on true rates, over all seeds (the extracted-rate parity keys are not
#        saved for it)
#
# The run pickles hold only the predictions, so the measured curves come from:
#   meas : VAc_collect_param_fit_extract_rates.pickle [case][noise][lam]['meas'],
#          the same regenerated measurements the NN was fit to (dat_noise = False,
#          so every seed sees the same realization; reproduces rmse_meas exactly)
#   val  : VAc_meas.pickle clean_meas[val_index:] (val itself is not saved; this
#          is the closest stored stand-in)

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

# switch for the model-optimum marks on the validation parity comparison page:
# False draws, in each panel, the model's own NN rate at its RTO solutions
# (VAc_perturb_plant_extract_polish.pickle, every id_mc and multistart seed) as a
# gray horizontal 5-95% band with a solid gray line at the mean; True drops them,
# giving the original figure.
model_hoz_mark_off = False

# validation fit comparison page: True shares one time axis across every panel
# and draws the time tick labels on the bottom row only; False gives every panel
# its own time ticks, as before.
val_common_x = True
val_h_pad    = 0.2    # padding between rows, in font-size units (default ~1.1)
val_w_pad    = 0.2    # padding between columns, same units; tight_layout still
                      # keeps room for each panel's own y tick labels

# ── constants ─────────────────────────────────────────────────────────────────
CI_LO, CI_HI = 5, 95          # percentile bounds for shaded confidence band

color_meas  = 'r'
# rextract (nonoise) / rextract_noise: kept clear of the colors the nn and bbox
# plots already use (red meas, blue/green/brown/purple/darkorange, royalblue/seagreen)
noise_color = {'nonoise': 'deeppink', 'noise': 'goldenrod'}
figsize_fit    = (8, 3)
figsize_parity = (5, 5)

plot_c = ['cEe', 'cEa', 'cA', 'cW', 'cV', 'cO', 'cC']   # column order of meas
pcat   = 385.     # rates are per catalyst mass; scale as in the nn parity plots
n_show = 3        # step responses shown on the fit pages
n_step = 280      # points per step response (rate_batch.shape[1])

# true-rate r1/r2 parity-axis limits copied from VAc_plot_train_val_param_nn.py
# (plant_rate_lims['test']) so these panels match the NN parity plots
lims_true = {'r1': [-0.860755399379108, 4.081780186685006],
             'r2': [-0.03863877187955254, 0.8300522986449541]}

# extracted-rate parity: (label, x key, y key, rate, data scale)
parity_extracted = [(r'$r_{1}$ (extracted)', 'r1_extracted', 'rn1_reconciled', 'r1', 1),
                    (r'$r_{2}$ (extracted)', 'r2_extracted', 'rn2_reconciled', 'r2', 1)]
# true-rate parity, as in VAc_plot_train_val_param_nn.py: v = VAc (r1),
# c = CO2. The saved CO2 species rate is 2 r2, so it is halved to give r2.
parity_true = [(r'$r_{t,1}$ (train)', 'rtv_meas', 'rnv_meas', 'r1', 1),
               (r'$r_{t,2}$ (train)', 'rtc_meas', 'rnc_meas', 'r2', 0.5),
               (r'$r_{v,1}$ (val)',   'rtv_val',  'rnv_val',  'r1', 1),
               (r'$r_{v,2}$ (val)',   'rtc_val',  'rnc_val',  'r2', 0.5)]
file_base = os.path.basename(__file__).replace('.py', '')


def rate_opt(data_meas, case, rk):
    """Plant rate r1 or r2 at the economic optimum, in the parity-plot scale."""
    return np.ravel(data_meas[case]['opti_conc'][rk])[-1] * pcat


def model_opt_rates(perturb, name, rk):
    """The model's own r1 or r2 at each of its RTO solutions (every id_mc and
    multistart seed), in the parity-plot scale. rate_2 in the perturb pickle is
    already r2 (not the CO2 species rate)."""
    key = perturb_key.get(name, name)
    if perturb is None or key not in perturb:
        return np.array([])
    return np.asarray(perturb[key]['rate_' + rk[1]], dtype=float).ravel() * pcat


def draw_model_opt_band(ax, r_m, label=None, below=True):
    """The model-optimum rates as the ensemble is drawn: a gray horizontal band
    over their CI_LO-CI_HI percentiles and a solid gray line at their mean.
    `label`, if given, is written at the right edge just below the band
    (below=True) or just above it (below=False)."""
    if r_m.size == 0:
        return
    lo, hi = np.percentile(r_m, CI_LO), np.percentile(r_m, CI_HI)
    ax.axhspan(lo, hi, color='gray', alpha=0.25, lw=0)
    ax.axhline(y=r_m.mean(), color='gray', ls='-', lw=0.8)
    if label:
        # x in axes coords (right edge), y in data coords (band edge)
        ax.text(0.97, lo if below else hi, label,
                transform=ax.get_yaxis_transform(), ha='right',
                va='top' if below else 'bottom', fontsize=8, color='k')


def data_lims(data_meas, case, runs_list, panels):
    """Shared limits per rate over every run of every group, widened to
    include r_opt. Used for the extracted-rate pages."""
    lims = {}
    for runs in runs_list:
        for _, xk, yk, rk, scale in panels:
            v = np.concatenate([np.ravel(np.asarray(d[k])) for d in runs
                                for k in (xk, yk)]) * pcat * scale
            r_opt = rate_opt(data_meas, case, rk)
            old = lims.get(rk, (np.inf, -np.inf))
            lims[rk] = [min(old[0], v.min(), r_opt), max(old[1], v.max(), r_opt)]
    return lims


def ci_band(arr):
    """(mean, lo, hi) over axis 0 of a stacked array."""
    return (arr.mean(axis=0),
            np.percentile(arr, CI_LO, axis=0),
            np.percentile(arr, CI_HI, axis=0))


# ── pages ─────────────────────────────────────────────────────────────────────
def plot_fit_page(pdf, t, meas, runs, pred_key, color, page_title):
    """Measurements in red vs the ensemble prediction (mean + CI band over the
    seeds in `runs`), over the first n_show step responses."""
    n     = n_show * n_step
    preds = np.array([np.asarray(d[pred_key])[:n] for d in runs])  # (n_mc, n, 7)
    mean, lo, hi = ci_band(preds)
    fig = plt.figure(figsize=figsize_fit)
    if title:
        fig.suptitle(page_title, fontsize=9)
    for i, key in enumerate(plot_c):
        ax = fig.add_subplot(2, 4, i + 1)
        ax.plot(t[:n], meas[:n, i], color_meas, lw=0.8, label='meas')
        if len(runs) > 1:
            ax.fill_between(t[:n], lo[:, i], hi[:, i], color=color, alpha=0.25,
                            label=f'{CI_LO}–{CI_HI}% CI')
        ax.plot(t[:n], mean[:, i], color=color, lw=1.0, label='mean')
        ax.set_ylabel(get_label(key, labels))
        if i >= 3:
            ax.set_xlabel(r'$t$ (hr)')
        if i == 0:
            ax.legend(fontsize=6)
    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def plot_parity_page(pdf, data_meas, case, runs, panels, color, page_title,
                     xlabel, ylabel, lims_by_rate):
    """Parity panels (2 per row) on the shared r1/r2 limits `lims_by_rate`.
    With several seeds: CI band + mean of the NN rate, sorted by the seed-mean x."""
    n_rows = (len(panels) + 1) // 2
    fig = plt.figure(figsize=(figsize_parity[0], figsize_parity[1] * n_rows / 2))
    if title:
        fig.suptitle(page_title, fontsize=9)
    for i, (plabel, xk, yk, rk, scale) in enumerate(panels):
        x_all = np.array([np.asarray(d[xk]) for d in runs]) * pcat * scale   # (n_mc, n_pts)
        y_all = np.array([np.asarray(d[yk]) for d in runs]) * pcat * scale
        x_mean = x_all.mean(axis=0)
        idx    = np.argsort(x_mean)
        xs, ys = x_mean[idx], y_all[:, idx]
        lims   = lims_by_rate[rk]
        ax = fig.add_subplot(n_rows, 2, i + 1)
        if ys.shape[0] == 1:
            ax.scatter(xs, ys[0], color=color, s=4, alpha=0.5, rasterized=True)
        else:
            y_mean, y_lo, y_hi = ci_band(ys)
            ax.fill_between(xs, y_lo, y_hi, color=color, alpha=0.3)
            ax.scatter(xs, y_mean, color=color, s=3, alpha=0.6, rasterized=True)
        ax.plot(lims, lims, 'k--', lw=1)
        r_opt = rate_opt(data_meas, case, rk)
        ax.axvline(x=r_opt, color='gray', lw=0.8)

        ax.text(r_opt+0.03, 0.03, rf' $x = r_{{{rk[1]}}}^\star$',
                transform=ax.get_xaxis_transform(),
                va='bottom', ha='left', fontsize=8, color='k')
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect('equal', adjustable='box')
        ax.set_title(plabel, fontsize=9)
        if i >= len(panels) - 2:   # bottom row only
            ax.set_xlabel(xlabel)
        if i % 2 == 0:             # left column only
            ax.set_ylabel(ylabel)
    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


# ── combined pages over the paper's cases ─────────────────────────────────────
# The paper's three incremental cases, in display order:
#   (name, noise tag, lam, uses the sim model in d['polished'])
# with the color each keeps in the RTO and gradient plots.
paper_cases = [('rextract',           'nonoise', 1e-4, False),
               ('rextract_noise',     'noise',   1.0,  False),
               ('rextract_noise_sim', 'noise',   1.0,  True)]
paper_color = {'rextract': 'deeppink', 'rextract_noise': 'goldenrod',
               'rextract_noise_sim': 'olive'}
# the perturb pickle keeps the old name of the sim model
perturb_key = {'rextract_noise_sim': 'rextract_noise_polished'}


def plot_val_fit_overlay_page(pdf, t, val, val_noisy, case_groups, page_title):
    """Validation fits of the paper cases on one page, laid out as in
    VAc_plot_train_val_param_nn.py: a (n_case x 7) grid, one row per case tagged
    (a), (b), (c), one column per species. Measurements in red (val_noisy for the
    noisy cases), each case in its own color as mean + light CI band."""
    n      = n_show * n_step
    n_rows = len(case_groups)
    n_cols = len(plot_c)
    fig = plt.figure(figsize=(0.62 * 2 * n_cols, 0.8 * 1.5 * n_rows))
    if title:
        fig.suptitle(page_title, fontsize=9)
    ax_x = None   # first panel; the others share its time axis when val_common_x
    for r, (name, noise, runs) in enumerate(case_groups):
        color = paper_color[name]
        y     = val_noisy if noise == 'noise' else val
        preds = np.array([np.asarray(d['val_pred'])[:n] for d in runs])  # (n_mc, n_p, 7)
        n_p   = preds.shape[1]
        mean, lo, hi = ci_band(preds)
        for c, key in enumerate(plot_c):
            ax = fig.add_subplot(n_rows, n_cols, r * n_cols + c + 1,
                                 sharex=ax_x if val_common_x else None)
            if ax_x is None:
                ax_x = ax
            if val_common_x and r != n_rows - 1:   # time ticks on the bottom row only
                ax.tick_params(labelbottom=False)
            ax.plot(t[:n], y[:n, c], color_meas, lw=0.8)
            if len(runs) > 1:
                ax.fill_between(t[:n_p], lo[:, c], hi[:, c], color=color, alpha=0.15)
            ax.plot(t[:n_p], mean[:, c], color=color, lw=1.0)
            # species tag (concentration symbol, no unit) above the top row
            if r == 0:
                ax.text(0.02, 1.04, rf'$c_{{{key[1:]}}}$', transform=ax.transAxes,
                        va='bottom', ha='left', fontsize=8)
            if r == n_rows - 1:   # x-label on the bottom row only
                ax.set_xlabel(r'$t$ (hr)')
            if c == 0:            # row label (a), (b), (c)
                ax.text(-0.32, 1.04, f'({chr(ord("a") + r)})',
                        transform=ax.transAxes, va='bottom', ha='left', color='k')
    # with the time ticks on the bottom row only, the rows can sit closer;
    # tight_layout still keeps room for the (b), (c) row labels
    plt.tight_layout(h_pad=val_h_pad if val_common_x else None, w_pad=val_w_pad)
    pdf.savefig(fig)
    plt.close(fig)


def plot_val_parity_summary_page(pdf, data_meas, case, case_groups, page_title,
                                 perturb=None):
    """Validation parity of the paper cases on one page, laid out as in
    VAc_plot_train_val_param_nn.py: a 2 x n_case grid, one column per case tagged
    (a), (b), (c), row 1 r_1 and row 2 r_2, on the shared limits lims_true."""
    val_rows = [(r'$r_{1}$', 'rtv_val', 'rnv_val', 'r1', 1),
                (r'$r_{2}$', 'rtc_val', 'rnc_val', 'r2', 0.5)]
    n_cols = len(case_groups)
    fig = plt.figure(figsize=(2 * n_cols, 5))
    if title:
        fig.suptitle(page_title, fontsize=9)
    for col, (name, noise, runs) in enumerate(case_groups):
        color = paper_color[name]
        for row, (rlabel, xk, yk, rk, scale) in enumerate(val_rows):
            ax = fig.add_subplot(2, n_cols, row * n_cols + col + 1)
            if row == 0:   # column identifier on the top-row panels only
                ax.set_title(f'({chr(ord("a") + col)})')
            x_all  = np.array([np.asarray(d[xk]) for d in runs]) * pcat * scale  # (n_mc, n_pts)
            y_all  = np.array([np.asarray(d[yk]) for d in runs]) * pcat * scale
            x_mean = x_all.mean(axis=0)
            idx    = np.argsort(x_mean)
            xs, ys = x_mean[idx], y_all[:, idx]
            if ys.shape[0] == 1:
                ax.scatter(xs, ys[0], color=color, s=4, alpha=0.5, rasterized=True)
            else:
                y_mean, y_lo, y_hi = ci_band(ys)
                ax.fill_between(xs, y_lo, y_hi, color=color, alpha=0.3)
                ax.scatter(xs, y_mean, color=color, s=3, alpha=0.6, rasterized=True)
            r_opt = rate_opt(data_meas, case, rk)
            lims  = lims_true[rk]
            ax.plot(lims, lims, 'k--', lw=1)
            ax.axvline(x=r_opt, color='gray', ls='-', lw=0.8)
            if not model_hoz_mark_off:   # the model's rate at its own RTO solutions
                # tag the band in the first column, as the r* line is: below the
                # band for r_1, above it for r_2
                draw_model_opt_band(ax, model_opt_rates(perturb, name, rk),
                                    label=(rf'$y = \hat{{r}}_{{{row + 1}}}^\star$'
                                           if col == 0 else None),
                                    below=(row == 0))
            ax.set_xlim(lims)
            ax.set_ylim(lims)
            ax.set_aspect('equal', adjustable='box')
            if row == 1:   # bottom row only; the top row shares the same x-axis
                ax.set_xlabel('Truth')
            if col == 0:   # first column: y-axis label, the r_1 / r_2 row text, r_opt tag
                ax.set_ylabel('Prediction')
                ax.text(0.03, 0.94, rlabel, transform=ax.transAxes,
                        va='top', ha='left')
                ax.text(r_opt + 0.03, 0.03, rf' $x = r_{{{row + 1}}}^\star$',
                        transform=ax.get_xaxis_transform(),
                        va='bottom', ha='left', fontsize=8, color='k')
    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


# ── main ──────────────────────────────────────────────────────────────────────
data_meas = PickleTool.load('VAc_meas.pickle', 'read')
# merged[case][noise][lam][mc] from VAc_collect_param_fit_nn_on_extract_rates.py
merged    = PickleTool.load('VAc_collect_param_fit_nn_on_extract_rates.pickle', 'read')
# merged_ex[case][noise][lam] from VAc_collect_param_fit_extract_rates.py
merged_ex = PickleTool.load('VAc_collect_param_fit_extract_rates.pickle', 'read')
# RTO solutions of each case (VAc_perturb_plant_extract_polish.py), for the
# model-optimum marks
perturb   = (None if model_hoz_mark_off
             else PickleTool.load('VAc_perturb_plant_extract_polish.pickle', 'read'))
noise_order = ['nonoise', 'noise']

# (case, noise, lam, runs) in display order
groups = []
for case in sorted(merged):
    if case not in data_meas:
        print(f'  WARNING: no measurement data for {case!r} in VAc_meas.pickle — skipping')
        continue
    for noise in [n for n in noise_order if n in merged[case]]:
        for lam in sorted(merged[case][noise]):
            by_mc = merged[case][noise][lam]
            runs  = [by_mc[mc] for mc in sorted(by_mc)]
            groups.append((case, noise, lam, runs))

# extracted-rate limits, shared across every (noise, lam) group of a case
lims_extracted = {case: data_lims(data_meas, case,
                                  [g[3] for g in groups if g[0] == case],
                                  parity_extracted)
                  for case in {g[0] for g in groups}}

with PdfPages(f'{file_base}.pdf') as pdf:
    for case, noise, lam, runs in groups:
        color = noise_color[noise]
        vi    = data_meas[case]['val_index']
        t     = data_meas[case]['time'] / 3600            # relative x-axis
        meas  = np.asarray(merged_ex[case][noise][lam]['meas'])
        val   = np.asarray(data_meas[case]['clean_meas'][vi:])
        base_title = f'case: {case} | {noise} | lam = {lam:g} | n={len(runs)} MC'
        print(f'  Plotting {base_title}')

        plot_fit_page(pdf, t, meas, runs, 'meas_pred', color,
                      f'Training fit — {base_title}')
        plot_fit_page(pdf, t, val, runs, 'val_pred', color,
                      f'Validation fit — {base_title}')
        plot_parity_page(pdf, data_meas, case, runs, parity_extracted, color,
                         f'Parity on extracted rates — {base_title}',
                         'Extracted', 'NN', lims_extracted[case])
        plot_parity_page(pdf, data_meas, case, runs, parity_true, color,
                         f'Parity on true rates — {base_title}',
                         'Truth', 'NN', lims_true)

        polished = [d['polished'] for d in runs if 'polished' in d]
        if polished:
            pol_title = (f'case: {case} | {noise} | lam = {lam:g} | '
                         f'n={len(polished)} MC | sim')
            plot_fit_page(pdf, t, meas, polished, 'meas_pred', color,
                          f'Training fit — {pol_title}')
            plot_fit_page(pdf, t, val, polished, 'val_pred', color,
                          f'Validation fit — {pol_title}')
            plot_parity_page(pdf, data_meas, case, polished, parity_true, color,
                             f'Parity on true rates — {pol_title}',
                             'Truth', 'NN', lims_true)

    # combined validation pages over the paper's three cases, appended last so
    # the page numbers above do not move
    for case in sorted({g[0] for g in groups}):
        by_key = {(noise, lam): runs for c, noise, lam, runs in groups if c == case}
        case_groups = []
        for name, noise, lam, sim in paper_cases:
            runs = by_key.get((noise, lam), [])
            if sim:
                runs = [d['polished'] for d in runs if 'polished' in d]
            if not runs:
                print(f'  skip {name}: no runs for {case} {noise} lam={lam:g}')
                continue
            case_groups.append((name, noise, runs))
        if not case_groups:
            continue
        vi  = data_meas[case]['val_index']
        t   = data_meas[case]['time'] / 3600
        val = np.asarray(data_meas[case]['clean_meas'][vi:])
        # as in VAc_plot_train_val_param_nn.py: the validation set is noise-free,
        # so 1 % noise is added for display in the noisy cases; one draw, shared
        # by both noisy rows
        val_noisy = val + val * 1e-2 * np.random.normal(size=val.shape)
        print(f'  Plotting validation comparison pages — case: {case}')
        plot_val_fit_overlay_page(pdf, t, val, val_noisy, case_groups,
                                  f'Validation fit comparison — case: {case}')
        plot_val_parity_summary_page(pdf, data_meas, case, case_groups,
                                     f'Validation parity comparison — case: {case}',
                                     perturb)


# summary: mean +/- 1.96 std over the seeds
def fmt_ci(vals):
    a = np.asarray(vals, dtype=float)
    return f'{a.mean():.4g} +/- {1.96 * (a.std(ddof=1) if len(a) > 1 else 0.0):.4g}'


def mean_ci(runs, key):
    return fmt_ci([float(d[key]) for d in runs])


def hrs(d):
    """Wall-clock training time of a run in hours (saved in minutes)."""
    return float(d['training_time']) / 60


# Training times: the rate extraction runs once per (noise, lam) and is shared
# by all seeds, so it has no spread. time_total adds it to each seed's NN fit
# (and, for the polished model, to its polish as well), so the incremental
# cases report the full cost of going from concentration data to a model.
keys = ['rmse_meas', 'rmse_val', 'rmse_r1_true', 'rmse_r2_true',
        'rmse_r1_extracted', 'rmse_r2_extracted']
print('\nSummary (mean +/- 1.96 std over MC seeds):')
for case, noise, lam, runs in groups:
    t_ex = hrs(merged_ex[case][noise][lam])
    print(f'  {case} {noise} lam={lam:g} [direct, n={len(runs)}]')
    for k in keys:
        print(f'    {k:18s} {mean_ci(runs, k)}')
    print(f'    {"time_extract (hr)":18s} {t_ex:.4g}')
    print(f'    {"time_nn (hr)":18s} {fmt_ci([hrs(d) for d in runs])}')
    print(f'    {"time_total (hr)":18s} {fmt_ci([t_ex + hrs(d) for d in runs])}')
    with_pol = [d for d in runs if 'polished' in d]
    if with_pol:
        polished = [d['polished'] for d in with_pol]
        print(f'  {case} {noise} lam={lam:g} [sim, n={len(polished)}]')
        for k in keys[:4]:   # no extracted-rate rmse for the polished model
            print(f'    {k:18s} {mean_ci(polished, k)}')
        print(f'    {"time_sim (hr)":18s} {fmt_ci([hrs(p) for p in polished])}')
        print(f'    {"time_total (hr)":18s} '
              f'{fmt_ci([t_ex + hrs(d) + hrs(d["polished"]) for d in with_pol])}')
