# [depends] %LIB%/utils.py
# [makes] pickle
#
# Collector for the rate-extraction lam scan (vac_extract_rates_lam.job).
#
# Each array task of the job runs VAc_param_fit_extract_rates.py for one
# (case, noise, lam) and drops its own pickle into pickle/ so parallel tasks
# never clobber each other.  This script grabs them all and merges them into ONE
# nested pickle named after itself (what the Makefile tracks:
# <script>.py -> <script>.pickle).
#
# Per-run filename pattern:
#   VAc_param_fit_extract_rates_{case}_{noise}_lam{lam}.pickle
#     noise : 'nonoise' | 'noise'     lam : '0.0001' | '0.001' | ... | '100000'
#
# Output nested layout (each leaf is the full per-run data dict, incl. lam and
# the per-step-response fitting_loss_conc / fitting_loss_reg for the L-curve):
#   merged[case][noise][lam]   (lam as float)

import sys, os, glob
sys.path.append('lib/')
from utils import PickleTool

root = os.path.dirname(os.path.abspath(__file__))
pickle_dir = os.path.join(root, 'pickle')

BASE = 'VAc_param_fit_extract_rates'
NOISE_TAGS = ('nonoise', 'noise')


def parse_name(fname):
    """Split a run pickle filename into (case, noise, lam), or None when the
    name doesn't match the lam-scan pattern."""
    stem = fname[:-len('.pickle')]
    if not stem.startswith(BASE + '_'):
        return None
    tok = stem[len(BASE) + 1:].split('_')
    # {case}_{noise}_lam{lam}
    if len(tok) < 3 or tok[-2] not in NOISE_TAGS or not tok[-1].startswith('lam'):
        return None
    try:
        lam = float(tok[-1][len('lam'):])
    except ValueError:
        return None
    case = '_'.join(tok[:-2])
    return case, tok[-2], lam


merged = {}
n_files = 0
paths = sorted(glob.glob(os.path.join(pickle_dir, f'{BASE}_*_lam*.pickle')))
for path in paths:
    parsed = parse_name(os.path.basename(path))
    if parsed is None:
        print(f'skip (unrecognized name): {os.path.basename(path)}')
        continue
    case, noise, lam = parsed
    payload = PickleTool.load(path, 'read')
    merged.setdefault(case, {}).setdefault(noise, {})[lam] = payload
    n_files += 1

out_base = os.path.basename(__file__).replace('.py', '')
PickleTool.save(merged, f'{out_base}.pickle')

# brief summary of what was merged
print(f'merged {n_files} run pickles from {pickle_dir} into {out_base}.pickle')
for case in sorted(merged):
    for noise in sorted(merged[case]):
        lams = sorted(merged[case][noise])
        print(f'  {case} {noise}: {len(lams)} lam = {[f"{l:g}" for l in lams]}')
