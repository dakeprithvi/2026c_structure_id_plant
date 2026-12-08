# [depends] %LIB%/VAc_struct_lib.py
# [depends] VAc_meas.pickle
# [depends] VAc_collect_param_fit_nn.pickle
# [depends] VAc_collect_param_fit_nn_on_extract_rates.pickle
# [depends] %LIB%/utils.py

# Rate gradients of the trained black-box fits and of the plant, on the same
# trajectory the fits were scored on. get_grad_nn / get_grad_plant both return
# (N, 2, 4): point x rate (r1, r2) x input (cEe, cA, cO, T). Note that
# d r2 / d cA is identically zero on both sides -- the r2 head never sees cA --
# so there are 7 non-trivial channels, not 8.
#
# Fits are read from the collected pickle written by VAc_collect_param_fit_nn.py,
#   merged[base][case_type][mc_iter][cheat_tag][noise_tag][kind]
# for the four cases (rmeas, cmeas_rinit, cmeas, cmeas_noise) at every mc_iter
# present for this case_type, plus the two-step hybrid models from the pickle
# written by VAc_collect_param_fit_nn_on_extract_rates.py,
#   merged_ex[case_type][noise_tag][lam][mc_iter]   (polished one in ['polished'])
# for rextract, rextract_noise and rextract_noise_polished. The plant gradients and the trajectory do not
# depend on the fit, so they are computed once and shared by all iterations and
# cases; only the NN block is per (mc_iter, case).
#
# Everything lands in one pickle, VAc_gradients.pickle:
#   data_save['iters']               -> the mc_iters that were differentiated
#   data_save[mc_iter][case]         -> that fit's NN gradients and rates
#   data_save['grad_plant_*'], ...   -> the shared plant block and trajectory
#
# The trajectory is regenerated here exactly as in VAc_param_fit_nn_param_noise.py
# (self-consistent solve with the true rates, then clipped), so the gradients line
# up point-for-point with the rtv_meas / rnv_meas arrays inside the fit pickles.
#
# Usage: python VAc_gradients.py <case_type>

import sys, os, gc
sys.path.append('lib/')
import numpy as np
from VAc_struct_lib import learning_dict
from utils import PickleTool
import jax.numpy as jnp
os.environ['JAX_PLATFORMS'] = 'cpu'
from jax import config
config.update("jax_enable_x64", True)

# the four cases, in canonical display order, as (cheat_tag, noise_tag, kind)
# coordinates into the collected pickle
cases = {
    'rmeas':       ('cheat',   'nonoise', 'direct'),
    'cmeas_rinit': ('cheat',   'nonoise', 'main'),
    'cmeas':       ('nocheat', 'nonoise', 'main'),
    'cmeas_noise': ('nocheat', 'noise',   'main'),
}
model_base = 'VAc_param_fit_nn_param_noise'

# the two-step hybrid models (NN rate heads trained on the extracted rates), as
# (noise_tag, lam, polished) coordinates into the extract-rates collected pickle
extract_cases = {
    'rextract':                ('nonoise', 1e-4, False),
    'rextract_noise':          ('noise',   1.0,  False),
    'rextract_noise_polished': ('noise',   1.0,  True),
}

# --- which collected fits to differentiate ---
# Usage: python VAc_gradients.py <case_type>
case_type = sys.argv[1] if len(sys.argv) > 1 else 'test'

os.makedirs('pickle', exist_ok=True)

log_file_base = os.path.basename(__file__).replace('.py', '')

# single consolidated pickle produced by VAc_collect_param_fit_nn.py:
#   merged[base][case_type][mc_iter][cheat_tag][noise_tag][kind]
merged = PickleTool.load('VAc_collect_param_fit_nn.pickle', 'read')
runs   = merged[model_base][case_type]
merged_ex = PickleTool.load('VAc_collect_param_fit_nn_on_extract_rates.pickle', 'read')
runs_ex   = merged_ex.get(case_type, {})
iters  = sorted(set(runs) | {mc for noise_tag, lam, _ in extract_cases.values()
                             for mc in runs_ex.get(noise_tag, {}).get(lam, {})})


def get_fit(case, mc_iter):
    """(fit, tags) for `case` at `mc_iter`, or None when that fit is absent.
    fit holds nvec, rmse_meas, rmse_val; the polished model's come from its
    'polished' entry (final nvec, the one its saved fits used)."""
    if case in cases:
        cheat_tag, noise_tag, kind = cases[case]
        try:
            fit = runs[mc_iter][cheat_tag][noise_tag][kind]
        except KeyError:
            return None
        return fit, {'cheat_tag': cheat_tag, 'noise_tag': noise_tag, 'kind': kind}
    noise_tag, lam, polished = extract_cases[case]
    try:
        fit = runs_ex[noise_tag][lam][mc_iter]
    except KeyError:
        return None
    if polished:
        if 'polished' not in fit:
            return None
        fit = fit['polished']
    return fit, {'noise_tag': noise_tag, 'lam': lam, 'polished': polished}


def to_numpy(d):
    """Copy of dict d with its jax arrays as numpy, so the results held through
    the sweep, and the pickle, carry no jax objects (pickling jax arrays makes a
    second, numpy copy of each at save time)."""
    return {k: np.asarray(v) if type(v).__module__.startswith('jax') else v
            for k, v in d.items()}


# Keep only what the sweep needs from each fit (nvec and its two RMSEs) and free
# the two collected pickles (~1.5 GB) before differentiating anything: holding
# them through the run pushed the machine low enough on memory for earlyoom to
# kill the save at the end.
all_cases = list(cases) + list(extract_cases)
fits = {}
for mc_iter in iters:
    for case in all_cases:
        got = get_fit(case, mc_iter)
        if got is not None:
            fit, tags = got
            fits[(case, mc_iter)] = ({k: fit[k] for k in ('nvec', 'rmse_meas', 'rmse_val')},
                                     tags)
del merged, runs, merged_ex, runs_ex
gc.collect()

print(f'case_type: {case_type}, mc_iters: {iters}', flush=True)

# pick the right case for training
data_meas = PickleTool.load('VAc_meas.pickle', 'read')
data = data_meas[case_type]

# data preparation
val_index = data['val_index']
meas_t  = data['time'][:val_index]
meas_c0 = data['meas'][0, :]
val_t   = data['time'][val_index:]

# params dict
params = {}
params['case']    = 0 if case_type in ['new', 'test'] else 1
params['dt0']     = 0.1
params['P']       = 882529.0
params['R']       = 8.314
params['Vr']      = 0.010752
params['e']       = 0.8
params['pcat']    = 385.0
params['mu']      = 0.03
params['extrap']  = 0.0
params['nt']      = 622.0
params['At']      = 0.25 * np.pi * (3.7e-2) ** 2
params['l']       = 10.0
params['weights'] = jnp.array([1, 1, 1, 1, 1, 1, 1])
params['time']    = data['time']
params['NEe']     = data['NEe']
params['NA']      = data['NA']
params['NO']      = data['NO']
params['NW']      = data['NW']
params['NV']      = data['NV']
params['NC']      = data['NC']
params['alpha']   = data['alpha']
params['beta']    = data['beta']
params['constQ']  = 1.0
params['T']       = data['T2']

mean_T = np.mean(data['T2'][:val_index])
std_T  = np.std(data['T2'][:val_index]) + 1e-2
params['mean'] = np.mean(data['meas'][:val_index], axis=0)
params['std']  = np.std(data['meas'][:val_index], axis=0)
params['mean'] = np.concatenate((params['mean'], np.array([mean_T])))
params['std']  = np.concatenate((params['std'],  np.array([std_T])))

# get functions from the bbox library
solve_ode      = learning_dict['solve_ode']
save_rxn       = learning_dict['save_rxn']
get_grad_nn    = learning_dict['get_grad_nn']
get_grad_plant = learning_dict['get_grad_plant']

# Consistency: Regenerate the trajectory from the SAME ODE solver used for the fit ---
params['rate_select'] = jnp.array([0.0])
sim = solve_ode(learning_dict['nvec'], meas_c0, data['time'], params)
sim_ys = sim.ys

eps = 1e-5
clean_meas = jnp.clip(sim_ys[:val_index], min=0.0, max=jnp.inf) + eps
clean_val  = jnp.clip(sim_ys[val_index:], min=0.0, max=jnp.inf) + eps
temp_meas  = params['T'][:val_index]
temp_val   = params['T'][val_index:]

print(f'trajectory regenerated: meas {clean_meas.shape}, val {clean_val.shape}', flush=True)

inputs = ['cEe', 'cA', 'cO', 'T']
rates  = ['r1', 'r2']

data_save = {}
data_save['iters']      = iters
data_save['case_type']  = case_type
data_save['model_base'] = model_base
data_save['cases']      = all_cases
data_save['inputs']     = inputs
data_save['rates']      = rates
data_save['mean']       = params['mean'].reshape(-1, 1)
data_save['std']        = params['std'].reshape(-1, 1)
data_save['val_index']  = val_index
data_save['meas_t']     = meas_t
data_save['val_t']      = val_t
data_save['clean_meas'] = clean_meas
data_save['clean_val']  = clean_val
data_save['temp_meas']  = temp_meas
data_save['temp_val']   = temp_val

# --- the plant is the same for every case and iteration: computed once ---
# get_grad_plant and the rt1/rt2 outputs of save_rxn carry nvec only to match
# get_grad_nn's signature; the true rate law does not use it, so the untrained
# nvec from the library serves here and no fit has to be loaded first.
nvec0 = learning_dict['nvec']
data_save['grad_plant_meas'] = get_grad_plant(nvec0, clean_meas, temp_meas, params)
data_save['grad_plant_val']  = get_grad_plant(nvec0, clean_val,  temp_val,  params)

# --- the same gradients at the plant optimum ---------------------------------
# One point, not a trajectory: the RTO sits here, so this is where a wrong
# sensitivity actually sends the optimiser the wrong way. opti_conc holds the
# optimal outlet concentrations and T from the plant's own RTO solve.
opt   = data['opti_conc']
c_opt = jnp.array([[opt[k] for k in ['cEe', 'cEa', 'cA', 'cW', 'cV', 'cO', 'cC']]])
T_opt = jnp.array([opt['T2']])
data_save['c_opt'] = np.asarray(c_opt).ravel()
data_save['T_opt'] = float(opt['T2'])
data_save['grad_plant_opt'] = get_grad_plant(nvec0, c_opt, T_opt, params)
rt1_opt, rt2_opt, _, _ = save_rxn(nvec0, c_opt, T_opt, params)
data_save['rt1_opt'], data_save['rt2_opt'] = rt1_opt, rt2_opt
rt1_meas, rt2_meas, _, _ = save_rxn(nvec0, clean_meas, temp_meas, params)
rt1_val,  rt2_val,  _, _ = save_rxn(nvec0, clean_val,  temp_val,  params)
data_save['rt1_meas'] = rt1_meas
data_save['rt2_meas'] = rt2_meas
data_save['rt1_val']  = rt1_val
data_save['rt2_val']  = rt2_val

# --- per iteration and case: NN gradients (N, 2, 4) and NN rates ---
# A case can be absent for a given iteration (the cluster job for that
# cheat/noise combination never finished), so missing ones are skipped and
# reported rather than killing the whole sweep.
for mc_iter in iters:
    print(f'mc_iter {mc_iter}:', flush=True)
    iter_save = {}
    for case in data_save['cases']:
        got = fits.get((case, mc_iter))
        if got is None:
            print(f'  skip {case}: no fit', flush=True)
            continue
        fit, tags = got
        tag_str = '/'.join(str(v) for v in tags.values())
        nvec = fit['nvec']     # 'best_nvec' holds the best-validation iterate instead
        _, _, rn1_meas, rn2_meas = save_rxn(nvec, clean_meas, temp_meas, params)
        _, _, rn1_val,  rn2_val  = save_rxn(nvec, clean_val,  temp_val,  params)

        case_save = dict(tags)
        case_save['grad_nn_meas'] = get_grad_nn(nvec, clean_meas, temp_meas, params)
        case_save['grad_nn_val']  = get_grad_nn(nvec, clean_val,  temp_val,  params)
        case_save['grad_nn_opt']  = get_grad_nn(nvec, c_opt, T_opt, params)
        _, _, rn1_opt, rn2_opt    = save_rxn(nvec, c_opt, T_opt, params)
        case_save['rn1_opt'], case_save['rn2_opt'] = rn1_opt, rn2_opt
        case_save['rn1_meas']     = rn1_meas
        case_save['rn2_meas']     = rn2_meas
        case_save['rn1_val']      = rn1_val
        case_save['rn2_val']      = rn2_val
        case_save['rmse_meas']    = fit['rmse_meas']
        case_save['rmse_val']     = fit['rmse_val']
        iter_save[case] = to_numpy(case_save)

        print(f'  {case} [{tag_str}]: '
              f'RMSE meas {float(fit["rmse_meas"]):.4f}, '
              f'val {float(fit["rmse_val"]):.4f}', flush=True)
    data_save[mc_iter] = iter_save

# --- one pickle for the whole sweep, named after this script ---
PickleTool.save(to_numpy(data_save), f'{log_file_base}.pickle')
print(f'\nwrote {log_file_base}.pickle: {len(iters)} mc_iters, '
      f'cases {data_save["cases"]}', flush=True)