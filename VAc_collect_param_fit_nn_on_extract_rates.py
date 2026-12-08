# [depends] %LIB%/utils.py
# [makes] pickle
#
# Collector for the two-step hybrid model (vac_extract_nn.job): NN rate heads
# trained directly on the extracted rates (VAc_param_fit_nn_on_extract_rates.py).
#
# Each array task runs one (case, mc, noise, lam) and drops its own pickle into
# pickle/ so parallel tasks never clobber each other.  This script grabs them
# all and merges them into ONE nested pickle named after itself (what the
# Makefile tracks: <script>.py -> <script>.pickle).
#
# Per-run filename pattern:
#   VAc_param_fit_nn_on_extract_rates_{case}_{mc}_{noise}_lam{lam}.pickle
#     mc    : 0 .. 19                 noise : 'nonoise' | 'noise'
#     lam   : rate-extraction lam the NN was trained on ('0.0001' | '1' | ...)
#
# Output nested layout (each leaf is the full per-run data dict):
#   merged[case][noise][lam][mc]   (lam as float, mc as int)
# i.e. VAc_collect_param_fit_extract_rates.pickle's merged[case][noise][lam]
# with the MC seeds one level further down.

import sys, os, glob
sys.path.append('lib/')
import numpy as np
from utils import PickleTool

root = os.path.dirname(os.path.abspath(__file__))
pickle_dir = os.path.join(root, 'pickle')

BASE = 'VAc_param_fit_nn_on_extract_rates'
NOISE_TAGS = ('nonoise', 'noise')


def parse_name(fname):
    """Split a run pickle filename into (case, mc, noise, lam), or None when the
    name doesn't match the pattern."""
    stem = fname[:-len('.pickle')]
    if not stem.startswith(BASE + '_'):
        return None
    tok = stem[len(BASE) + 1:].split('_')
    # {case}_{mc}_{noise}_lam{lam}
    if (len(tok) < 4 or tok[-2] not in NOISE_TAGS or not tok[-1].startswith('lam')
            or not tok[-3].isdigit()):
        return None
    try:
        lam = float(tok[-1][len('lam'):])
    except ValueError:
        return None
    case = '_'.join(tok[:-3])
    return case, int(tok[-3]), tok[-2], lam


def to_numpy(x):
    """Recursively turn JAX arrays into numpy. The run pickles store jax Arrays,
    which are slow to unpickle and hold extra memory; holding all 40 runs as jax
    pushed the machine low enough on memory for earlyoom to kill the collector."""
    if isinstance(x, dict):
        return {k: to_numpy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_numpy(v) for v in x)
    if type(x).__module__.startswith('jax'):
        return np.asarray(x)
    return x


merged = {}
n_files = 0
paths = sorted(glob.glob(os.path.join(pickle_dir, f'{BASE}_*_lam*.pickle')))
for path in paths:
    parsed = parse_name(os.path.basename(path))
    if parsed is None:
        print(f'skip (unrecognized name): {os.path.basename(path)}')
        continue
    case, mc, noise, lam = parsed
    payload = to_numpy(PickleTool.load(path, 'read'))
    (merged.setdefault(case, {})
           .setdefault(noise, {})
           .setdefault(lam, {}))[mc] = payload
    n_files += 1

out_base = os.path.basename(__file__).replace('.py', '')
PickleTool.save(merged, f'{out_base}.pickle')

# brief summary of what was merged
print(f'merged {n_files} run pickles from {pickle_dir} into {out_base}.pickle')
for case in sorted(merged):
    for noise in sorted(merged[case]):
        for lam in sorted(merged[case][noise]):
            mcs = sorted(merged[case][noise][lam])
            print(f'  {case} {noise} lam={lam:g}: {len(mcs)} MC = {mcs}')
