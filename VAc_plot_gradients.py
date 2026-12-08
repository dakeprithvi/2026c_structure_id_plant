# [depends] %LIB%/utils.py
# [depends] %LIB%/config.py
# [depends] VAc_gradients.pickle

# Parity plots of the rate gradients written by VAc_gradients.py: the plant's
# d r / d X on the x-axis against the black-box NN's on the y-axis. One page per
# case (rmeas, cmeas_rinit, cmeas, cmeas_noise, rextract, rextract_noise,
# rextract_noise_polished), one column per (rate, input)
# channel, one row per split (train / validation). d r2 / d cA is identically
# zero on both sides -- the r2 head never sees cA -- so 7 of the 8 channels are
# drawn.
#
# VAc_gradients.py writes one pickle for the whole sweep:
#   data['iters']           -> the mc_iters it differentiated
#   data[mc_iter][case]     -> that fit's NN gradients and rates
#   data['grad_plant_*']    -> the plant block, shared by every iter and case
# so the bands below are taken over data['iters'] and the plant side is read
# once from the top level.
#
# Usage: python VAc_plot_gradients.py

import sys, os
sys.path.append('lib/')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from utils import PickleTool
from config import labels
os.environ['JAX_PLATFORMS'] = 'cpu'

# master switch for figure titles: True adds the suptitle to every page, False
# leaves the plots untitled (e.g. for paper figures).
title = False

# ── constants ─────────────────────────────────────────────────────────────────
# band over the identification MC runs; a single run falls back to plain scatter
CI_LO, CI_HI = 5, 95

color_train = 'blue'
color_val   = 'darkorange'
figsize_grad = (16, 3.2)   # one row: validation only
# gradients carry the same catalyst-density factor the rate parity pages apply
# to r itself, so train/val panels stay on the plotted rate's units
grad_scale = 385.

# columns of the page, one per channel of the (N, 2, 4) gradient blocks:
# (rate index, input index, rate key, input key). (1, 1) = d r2 / d cA is
# omitted: cA is not an input to that head, so it is identically zero on both
# sides.
grad_channels = [
    (0, 0, 'r1_end', 'cEe'),
    (0, 1, 'r1_end', 'cA'),
    (0, 2, 'r1_end', 'cO'),
    (0, 3, 'r1_end', 'T2'),
    (1, 0, 'r2_end', 'cEe'),
    (1, 2, 'r2_end', 'cO'),
    (1, 3, 'r2_end', 'T2'),
]

# rows of the page: (split label, plant key, NN key, color). The plant block is
# shared by every case and sits at the top level of the pickle; the NN block is
# per case.
grad_splits = [
    ('Train',      'grad_plant_meas', 'grad_nn_meas', color_train),
    ('Validation', 'grad_plant_val',  'grad_nn_val',  color_val),
]

# the parity pages draw the held-out split only, in the case's own colour
parity_split = ('Validation', 'grad_plant_val', 'grad_nn_val')

# plant is red, each case keeps the palette used elsewhere
color_plant  = 'r'
case_color   = {'rmeas': 'blue', 'cmeas_rinit': 'green', 'cmeas': 'darkorange',
                'cmeas_noise': 'purple',
                # the two-step hybrid models, as in their own fit plots
                'rextract': 'deeppink', 'rextract_noise': 'goldenrod',
                'rextract_noise_polished': 'olive'}
# display names: the pickle keeps the old 'rextract_noise_polished' key, shown
# under the paper's name rextract_noise_sim
display_name = {'rextract_noise_polished': 'rextract_noise_sim'}

# last page: the at-optimum comparison as a dot plot, one panel per channel laid
# out 2 x 4 with the eighth cell left empty. In each panel the cases are rows and
# every MC run is one dot, jittered vertically within its row.
spread_grid   = (2, 4)     # panels down, panels across (7 channels, 8th cell empty)
panel_w_dots  = 2.2        # width of one panel, inches
row_h_dots    = 0.32       # height of one case's row inside a panel, inches
dot_jitter    = 0.25       # vertical jitter of the dots, in row units (rows 1 apart)
dot_seed      = 0          # fixed jitter so the page is reproducible

# the page draws every gradient channel, one panel each
spread_channels = grad_channels

file_base = os.path.basename(__file__).replace('.py', '')


def grad_label(rate_key, input_key):
    """LaTeX label for d r_i / d X, built from the shared symbol table."""
    r = labels[rate_key].strip('$')
    x = labels[input_key].strip('$')
    return rf'$\partial {r} / \partial {x}$'


# ── pages ─────────────────────────────────────────────────────────────────────
def plot_gradient_parity_page(pdf, data, runs, case, color, page_title):
    """Validation gradient parity for one case: one column per channel, drawn in
    the case's own colour.

    Points on the 1:1 line mean the fit recovered the local sensitivity, not just
    the rate value. With more than one identification MC the band is the
    CI_LO-CI_HI percentile of the NN gradient over the MC runs and the points are
    its mean; the plant gradient does not depend on the fit, so the x-axis is
    common to every run.
    """
    split, plant_key, nn_key = parity_split
    mcs = [mc for mc in sorted(runs) if case in runs[mc]]
    fig = plt.figure(figsize=figsize_grad)
    if title:
        fig.suptitle(page_title)
    for col, (i, j, rate_key, input_key) in enumerate(grad_channels):
        # plant side is fit-independent: one block for the whole sweep
        x = np.array(data[plant_key])[:, i, j] * grad_scale
        y = np.array([np.array(runs[mc][case][nn_key])[:, i, j] * grad_scale
                      for mc in mcs])                       # (n_mc, N)
        order = np.argsort(x)
        x, y = x[order], y[:, order]
        lims = [min(x.min(), y.min()), max(x.max(), y.max())]

        ax = fig.add_subplot(1, len(grad_channels), col + 1)
        if y.shape[0] > 1:
            ax.fill_between(x, np.percentile(y, CI_LO, axis=0),
                            np.percentile(y, CI_HI, axis=0),
                            color=color, alpha=0.3, lw=0)
            ax.scatter(x, y.mean(axis=0), color=color, s=4, alpha=0.5,
                       rasterized=True)
        else:
            ax.scatter(x, y[0], color=color, s=4, alpha=0.5, rasterized=True)
        ax.plot(lims, lims, 'k--', lw=1)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect('equal', adjustable='box')
        ax.ticklabel_format(style='sci', scilimits=(0, 0))
        ax.set_title(grad_label(rate_key, input_key))
        ax.set_xlabel('True')
        if col == 0:
            ax.set_ylabel(display_name.get(case, case), color=color)
    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def optimum_errors(data, runs, cases, channel):
    """Percent error in one at-optimum gradient channel, per case.

    The plant gradient does not depend on the fit, so a case's error is
    100 (g_true - g) / g_true over its identification MC runs; grad_scale
    cancels but is kept so the numbers match the other pages.
    """
    i, j = channel[0], channel[1]
    mcs = sorted(runs)
    truth = float(np.array(data['grad_plant_opt'])[0, i, j]) * grad_scale
    per_case = {}
    for case in cases:
        y = np.array([float(np.array(runs[mc][case]['grad_nn_opt'])[0, i, j])
                      for mc in mcs if case in runs[mc]]) * grad_scale
        if y.size:
            per_case[case] = (truth - y) / truth * 100.
    return per_case


def plot_optimum_dots_page(pdf, data, runs, cases, channels, page_title):
    """The at-optimum gradient errors for every channel as a dot plot: one panel
    per channel, laid out spread_grid with the spare cell left empty.

    In each panel the cases are rows, in the pickle's case order, and every MC
    run is one dot, jittered vertically within its row so coincident runs stay
    visible. Every model is scored at the same point, so the plant sits at zero
    and is drawn as the black line: a row's offset from it is that model's bias,
    its width the run-to-run spread. The x-window is per channel, symmetric
    about the plant, since the errors in each channel run over their own range.
    """
    per_chan = [(ch, optimum_errors(data, runs, cases, ch)) for ch in channels]
    per_chan = [(ch, pc) for ch, pc in per_chan if pc]
    if not per_chan:
        return

    n_down, n_across = spread_grid
    fig, axes = plt.subplots(n_down, n_across, sharey=True, squeeze=False,
                             figsize=(panel_w_dots * n_across,
                                      row_h_dots * len(cases) * n_down + 1.0))
    if title:
        fig.suptitle(page_title, fontsize=10)
    rng = np.random.default_rng(dot_seed)
    for k, ax in enumerate(axes.flat):
        if k >= len(per_chan):          # the spare cell
            ax.axis('off')
            continue
        (_, _, rate_key, input_key), per_case = per_chan[k]
        for r, case in enumerate(cases):
            if case not in per_case:
                continue
            e = per_case[case]
            y = r + rng.uniform(-dot_jitter, dot_jitter, size=e.size)
            ax.scatter(e, y, s=9, color=case_color.get(case, 'gray'),
                       alpha=0.75, lw=0, rasterized=True)
        ax.axvline(x=0., color='k', lw=1.2, zorder=3)          # the plant
        x_max = 1.08 * max(np.abs(e).max() for e in per_case.values())
        ax.set_xlim(-x_max, x_max)
        ax.set_xlabel(f'Error in {grad_label(rate_key, input_key)} (\%)', fontsize=9)
        #ax.grid(axis='x', lw=0.3, alpha=0.5)
        ax.tick_params(labelsize=7)
        if k % n_across == 0:           # first column: the case names, in colour
            ax.set_yticks(range(len(cases)))
            ax.set_yticklabels([display_name.get(c, c) for c in cases], fontsize=8)
            for t, c in zip(ax.get_yticklabels(), cases):
                t.set_color(case_color.get(c, 'gray'))
    axes[0, 0].set_ylim(len(cases) - 0.5, -0.5)                # first case on top
    plt.tight_layout()
    pdf.savefig(fig, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


# ── main ──────────────────────────────────────────────────────────────────────
# Usage: python VAc_plot_gradients.py
data = PickleTool.load('VAc_gradients.pickle', 'read')

# the sweep: one entry per mc_iter, each a dict of the cases that finished
runs = {mc: data[mc] for mc in data['iters']}

print(f'Plant case: {data["case_type"]}, mc_iters: {sorted(runs)}')
print(f'gradients: meas {np.shape(data["grad_plant_meas"])}, '
      f'val {np.shape(data["grad_plant_val"])}')

# one page per case, in the canonical order the gradient pickle recorded
with PdfPages(f'{file_base}.pdf') as pdf:
    for case in data['cases']:
        n_mc = sum(case in runs[mc] for mc in runs)
        if n_mc == 0:
            print(f'  skip {case}: no fit in any mc_iter')
            continue
        page_title = (f'Validation gradient parity — {display_name.get(case, case)} |'
                      f'n={n_mc} MC ')
        print(f'  Plotting {page_title}')
        plot_gradient_parity_page(pdf, data, runs, case,
                                  case_color.get(case, 'gray'), page_title)

    # last page: the error in every gradient channel at the plant optimum, one
    # panel per channel, one dot per MC run, the cases as rows
    if 'grad_plant_opt' in data:
        print(f'  Plotting the spread of all models over '
              f'{[grad_label(r, x) for _, _, r, x in spread_channels]}')
        plot_optimum_dots_page(
            pdf, data, runs, list(data['cases']), spread_channels,
            f'Error in the rate gradients\nat the plant optimum '
            f'| n={len(runs)} MC')
    else:
        print('  NOTE: no grad_plant_opt in the pickle — re-run VAc_gradients.py')

print(f'  Wrote {file_base}.pdf')
