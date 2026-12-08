# [depends] %LIB%/utils.py
# [makes] pickle
#
# Collector for the hidden-width-16 runs of vac_id_h16.job. Same as
# VAc_collect_param_fit_nn.py, but for the per-run pickles tagged _h16, which
# that collector skips. The output has the same nested layout, so the plot
# scripts can read either pickle.
#
# Per-run filename pattern produced by VAc_param_fit_nn_param_noise.py (WIDTH=16):
#   {base}_{case_type}_{mc_iter}_{cheat_tag}_{noise_tag}_h16[_direct].pickle
#     base      : 'VAc_param_fit_nn_param_noise'
#     cheat_tag : 'cheat' or 'nocheat'
#     noise_tag : 'noise' or 'nonoise'
#     _direct   : present only for the cheat-pretraining result
#
# Output nested layout:
#   merged[base][case_type][mc_iter][cheat_tag][noise_tag][kind]
#     case_type : e.g. 'test'
#     mc_iter   : int
#     kind      : 'main' (the fit result) or 'direct' (cheat-pretraining result)

import sys, os, glob
sys.path.append('lib/')
from utils import PickleTool

# read the per-run pickles relative to this script, so the collector works the
# same whether it's run from the repo root or from the Makefile's build dir.
root = os.path.dirname(os.path.abspath(__file__))
pickle_dir = os.path.join(root, 'pickle')

WIDTH_TAG = '_h16'
# check the longer tag first in each pair, since the shorter one is a suffix of
# it ('cheat' is a suffix of 'nocheat'; 'noise' is a suffix of 'nonoise').
CHEAT_TAGS = ('nocheat', 'cheat')
NOISE_TAGS = ('nonoise', 'noise')


def parse_name(fname):
    """Split an _h16 run-pickle filename into
    (base, case_type, mc_iter, cheat_tag, noise_tag, kind).

    Returns None for files that don't match the expected pattern.
    Example: VAc_param_fit_nn_param_noise_test_3_cheat_nonoise_h16_direct.pickle
          -> ('VAc_param_fit_nn_param_noise', 'test', 3, 'cheat', 'nonoise', 'direct')
    """
    stem = fname[:-len('.pickle')]
    kind = 'main'
    if stem.endswith('_direct'):
        kind = 'direct'
        stem = stem[:-len('_direct')]
    if not stem.endswith(WIDTH_TAG):
        return None   # not a width-16 run
    stem = stem[:-len(WIDTH_TAG)]
    for ntag in NOISE_TAGS:
        if stem.endswith('_' + ntag):
            noise_tag = ntag
            stem = stem[:-len('_' + ntag)]
            break
    else:
        return None
    for ctag in CHEAT_TAGS:
        if stem.endswith('_' + ctag):
            cheat_tag = ctag
            stem = stem[:-len('_' + ctag)]
            break
    else:
        return None
    try:
        base, case_type, mc = stem.rsplit('_', 2)
        mc_iter = int(mc)
    except ValueError:
        return None
    return base, case_type, mc_iter, cheat_tag, noise_tag, kind


merged = {}
n_files = 0
paths = sorted(glob.glob(os.path.join(pickle_dir, f'VAc_param_fit_nn_param_noise_*{WIDTH_TAG}*.pickle')))
for path in paths:
    parsed = parse_name(os.path.basename(path))
    if parsed is None:
        print(f'skip (unrecognized name): {os.path.basename(path)}')
        continue
    base, case_type, mc_iter, cheat_tag, noise_tag, kind = parsed
    node = (merged.setdefault(base, {})
                  .setdefault(case_type, {})
                  .setdefault(mc_iter, {})
                  .setdefault(cheat_tag, {})
                  .setdefault(noise_tag, {}))
    node[kind] = PickleTool.load(path, 'read')
    n_files += 1

# write the single consolidated pickle next to the cwd, named after this script
out_base = os.path.basename(__file__).replace('.py', '')
PickleTool.save(merged, f'{out_base}.pickle')

# brief summary of what was merged
print(f'merged {n_files} run pickles from {pickle_dir} into {out_base}.pickle')
for base in sorted(merged):
    for case_type in sorted(merged[base]):
        iters = sorted(merged[base][case_type])
        ctags = sorted({c for m in merged[base][case_type].values() for c in m})
        ntags = sorted({n for m in merged[base][case_type].values()
                        for c in m.values() for n in c})
        print(f'  {base} | {case_type}: mc_iters={iters} '
              f'cheat_tags={ctags} noise_tags={ntags}')
