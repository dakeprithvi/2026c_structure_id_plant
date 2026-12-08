# [depends] %LIB%/VAc_struct_lib.py
# [depends] VAc_meas.pickle
# [depends] %LIB%/utils.py

import sys, os, jax, optax, time
sys.path.append('lib/')
import numpy as np
import VAc_struct_lib as _bbox_mod
from VAc_struct_lib import (learning_dict, rate_1, rate_2, dum_input_1, dum_input_2)
from utils import PickleTool
import jax.numpy as jnp
# ensure some high-level settings for JAX. The NN modules set
# param_dtype=float64 at their Dense layers, so nvec is float64 from init and
# stays float64 throughout (no later promotion needed for the LBFGS phases).
os.environ['JAX_PLATFORMS'] = 'cpu'
from jax import config
config.update("jax_enable_x64", True)

# --- capacity scan of the rate NNs (reviewer 4, point 5) ---
# For each hidden width in widths (serially), the NN rate heads are fitted DIRECTLY to the TRUE rates at the
# noise-free training states (the cheat / rmeas stage of VAc_param_fit_nn_param_noise.py, no ODE in the loss):
# AdamW, then the full lbfgs_max LBFGS steps (no early stopping), with the training and validation rate loss
# logged every chunk. Rates only, no ODE solves. This gives the best fit each network size can reach with
# perfect data.
# One fixed init seed for all widths; all widths are saved in a single pickle.
# Usage: python VAc_param_fit_nn_size_scan.py <case_type>
case_type = sys.argv[1] if len(sys.argv) > 1 else 'test'
widths    = [2, 4, 8, 16, 32, 64]   # hidden-layer widths of rate_1, rate_2
init_seed = 0                       # single seed for the NN initialization

epoch_rxn_adamw = 5000    # AdamW steps on the rxn-rate loss
lr_rxn          = 1e-2
lbfgs_chunk     = 2000    # LBFGS steps between two evaluations of the fit
lbfgs_max       = 60000   # LBFGS steps, run in full for every width (no early stopping)

os.makedirs('log', exist_ok=True)
os.makedirs('pickle', exist_ok=True)

# one log file for the whole scan
log_file_base = os.path.basename(__file__).replace('.py', '')
log_handle = open(f'log/{log_file_base}.txt', 'w')
sys.stdout = log_handle

print(f'case_type: {case_type}, widths: {widths}, init_seed: {init_seed}', flush=True)

# pick the right case for training
data_meas = PickleTool.load('VAc_meas.pickle', 'read')
data = data_meas[case_type]

# data preparation: the noise-free training and validation states (no ODE solves needed for a rate fit;
# the concentration RMSE is computed once per width after the fit)
val_index = data['val_index']
meas_t  = data['time'][:val_index]
val_t   = data['time'][val_index:]
clean_meas = jnp.asarray(data['clean_meas'][:val_index])
clean_val  = jnp.asarray(data['clean_meas'][val_index:])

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
save_rxn  = learning_dict['save_rxn']
solve_ode = learning_dict['solve_ode']

# NN rate model in the ODE (for the concentration RMSE after each fit)
params['rate_select'] = jnp.array([2.0])

temp_meas = params['T'][:val_index]
temp_val  = params['T'][val_index:]

# true rates at the training states are the (fixed) regression targets (independent of the NN weights)
r1, r2, _, _ = save_rxn(_bbox_mod.nvec, clean_meas, temp_meas, params)
r1_mean, r1_std = r1.mean(), r1.std()
r2_mean, r2_std = r2.mean(), r2.std()

# nvec3 (the affine denorm mean/scale) from the true-rate stats, FROZEN; only nvec1, nvec2 move
nvec3 = jnp.array([[jnp.log10(r1_mean), jnp.log10(r1_std)],
                   [jnp.log10(r2_mean), jnp.log10(r2_std)]])

@jax.jit
def loss_rxn(nvec, meas, temp_meas, params):
    rt1, rt2, rn1, rn2 = save_rxn(nvec, meas, temp_meas, params)
    # normalize
    rtn1, rnn1 = (rt1 - r1_mean) / r1_std, (rn1 - r1_mean) / r1_std
    rtn2, rnn2 = (rt2 - r2_mean) / r2_std, (rn2 - r2_mean) / r2_std
    # get mean difference
    err = jnp.mean(jnp.square(rtn1 - rnn1)) + jnp.mean(jnp.square(rtn2 - rnn2))
    return err

optimizer = optax.adamw(learning_rate=lr_rxn)

@jax.jit
def training_rxn_step(nvec, meas, temp_meas, params, opt_state):
    grad_fn = jax.value_and_grad(loss_rxn)
    loss, grad = grad_fn(nvec, meas, temp_meas, params)
    g1, g2, g3 = grad
    grad = (g1, g2, jnp.zeros_like(g3))   # freeze nvec3
    updates, opt_state = optimizer.update(grad, opt_state, nvec)
    u1, u2, u3 = updates
    updates = (u1, u2, jnp.zeros_like(u3))
    nvec = optax.apply_updates(nvec, updates)
    return nvec, opt_state, loss

rxn_lbfgs_opt = optax.lbfgs()

@jax.jit
def lbfgs_rxn_step(nvec, meas, temp_meas, params, opt_state):
    def value_fn(nv):
        return loss_rxn(nv, meas, temp_meas, params)
    value_and_grad = optax.value_and_grad_from_state(value_fn)
    loss, grad = value_and_grad(nvec, state=opt_state)
    g1, g2, g3 = grad
    grad = (g1, g2, jnp.zeros_like(g3))   # freeze nvec3
    updates, opt_state = rxn_lbfgs_opt.update(
        grad, opt_state, nvec, value=loss, grad=grad, value_fn=value_fn)
    u1, u2, u3 = updates
    updates = (u1, u2, jnp.zeros_like(u3))
    nvec = optax.apply_updates(nvec, updates)
    return nvec, opt_state, loss

# fit quality on rates only: rate loss and rate rmse vs true rates (relative RMS in %, normalized by the mean
# absolute true rate) on the training and on the validation states
def evaluate(nvec):
    rate_loss = loss_rxn(nvec, clean_meas, temp_meas, params)
    rate_loss_val = loss_rxn(nvec, clean_val, temp_val, params)
    rt1, rt2, rn1, rn2 = save_rxn(nvec, clean_meas, temp_meas, params)
    rmse_r1 = 100 * jnp.sqrt(jnp.mean((rn1 - rt1) ** 2)) / jnp.mean(jnp.abs(rt1))
    rmse_r2 = 100 * jnp.sqrt(jnp.mean((rn2 - rt2) ** 2)) / jnp.mean(jnp.abs(rt2))
    vt1, vt2, vn1, vn2 = save_rxn(nvec, clean_val, temp_val, params)
    rmse_r1_val = 100 * jnp.sqrt(jnp.mean((vn1 - vt1) ** 2)) / jnp.mean(jnp.abs(vt1))
    rmse_r2_val = 100 * jnp.sqrt(jnp.mean((vn2 - vt2) ** 2)) / jnp.mean(jnp.abs(vt2))
    return [float(rate_loss), float(rmse_r1), float(rmse_r2), float(rate_loss_val), float(rmse_r1_val), float(rmse_r2_val)]

# history columns: lbfgs steps, rate loss, rmse_r1, rmse_r2, rate loss val, rmse_r1_val, rmse_r2_val
def show(h):
    print(f'[lbfgs] steps {h[0]:6d} | rate loss {h[1]:.4e}, rmse r1 {h[2]:.3f} %, r2 {h[3]:.3f} % '
          f'| val: rate loss {h[4]:.4e}, rmse r1 {h[5]:.3f} %, r2 {h[6]:.3f} %', flush=True)

results = {}
for width in widths:
    # hidden-layer width of rate_1, rate_2 (read when the networks are built and traced)
    _bbox_mod.HIDDEN = width
    nvec1 = rate_1.init(jax.random.PRNGKey(init_seed),     dum_input_1)
    nvec2 = rate_2.init(jax.random.PRNGKey(init_seed + 1), dum_input_2)
    nvec  = (nvec1, nvec2, nvec3)
    nn_param_count = sum(int(np.size(leaf)) for leaf in jax.tree_util.tree_leaves(nvec))
    print(f'\n=== width {width}: nn_param_count {nn_param_count} ===', flush=True)

    # --- AdamW on the rxn-rate loss ---
    tic = time.time()
    opt_state = optimizer.init(nvec)
    for step in range(epoch_rxn_adamw):
        nvec, opt_state, loss = training_rxn_step(nvec, clean_meas, temp_meas, params, opt_state)
        if step % 500 == 0:
            print(f'[rxn-adam]  Epoch: {step}, Loss: {loss:.6f}', flush=True)

    # --- LBFGS for the full lbfgs_max steps, in chunks (fit quality logged after every chunk) ---
    lbfgs_state = rxn_lbfgs_opt.init(nvec)
    history = [[0] + evaluate(nvec)]
    show(history[-1])
    lbfgs_steps = 0
    while lbfgs_steps < lbfgs_max:
        for step in range(lbfgs_chunk):
            nvec, lbfgs_state, loss = lbfgs_rxn_step(nvec, clean_meas, temp_meas, params, lbfgs_state)
        lbfgs_steps += lbfgs_chunk
        history.append([lbfgs_steps] + evaluate(nvec))
        show(history[-1])
    toc = time.time()
    training_time = (toc - tic) / 60  # minutes

    # concentration fit of the trained model: one-pass simulation of the training and validation records
    # (same RMSE as rmse_meas / rmse_val of VAc_param_fit_nn_param_noise.py, against the noise-free data)
    try:
        meas_pred = solve_ode(nvec, clean_meas[0], meas_t, params)
        val_pred  = solve_ode(nvec, clean_val[0],  val_t,  params)
        rmse_meas = float(jnp.sqrt(jnp.mean(jnp.square((clean_meas - meas_pred.ys) / params['mean'][:7]))))
        rmse_val  = float(jnp.sqrt(jnp.mean(jnp.square((clean_val  - val_pred.ys)  / params['mean'][:7]))))
    except Exception as err:   # a simulation that runs away must not stop the scan
        print(f' concentration simulation failed: {err}', flush=True)
        rmse_meas, rmse_val = np.nan, np.nan

    res = {}
    res['width']          = width
    res['nn_param_count'] = nn_param_count
    res['nvec']           = nvec
    res['history']        = np.array(history)
    res['history_cols']   = ['lbfgs_steps', 'rate_loss', 'rmse_r1', 'rmse_r2', 'rate_loss_val', 'rmse_r1_val', 'rmse_r2_val']
    res['rate_loss']      = history[-1][1]
    res['rmse_r1']        = history[-1][2]
    res['rmse_r2']        = history[-1][3]
    res['rate_loss_val']  = history[-1][4]
    res['rmse_r1_val']    = history[-1][5]
    res['rmse_r2_val']    = history[-1][6]
    res['rmse_meas']      = rmse_meas
    res['rmse_val']       = rmse_val
    res['lbfgs_steps']    = lbfgs_steps
    res['training_time']  = training_time
    results[width] = res

    print(f' training time (min): {training_time}', flush=True)
    print(f' width {width} ({nn_param_count} parameters): rmse_r1 {res["rmse_r1"]:.3f} %, rmse_r2 {res["rmse_r2"]:.3f} % | '
          f'val: rmse_r1 {res["rmse_r1_val"]:.3f} %, rmse_r2 {res["rmse_r2_val"]:.3f} %', flush=True)
    print(f' concentrations: RMSE meas {rmse_meas:.5f}, RMSE val {rmse_val:.5f}', flush=True)

    # save after every width, so a finished width is kept if the scan stops early
    data_out = {}
    data_out['case_type'] = case_type
    data_out['init_seed'] = init_seed
    data_out['mean']      = params['mean'].reshape(-1, 1)
    data_out['std']       = params['std'].reshape(-1, 1)
    data_out['results']   = results
    PickleTool.save(data_out, f'{log_file_base}.pickle')

print('\n width | params | rmse r1, r2 (train) | rmse r1, r2 (val) | RMSE meas, RMSE val (conc)', flush=True)
for width, res in results.items():
    print(f' {width:5d} | {res["nn_param_count"]:6d} | {res["rmse_r1"]:7.3f} {res["rmse_r2"]:7.3f} % | '
          f'{res["rmse_r1_val"]:7.3f} {res["rmse_r2_val"]:7.3f} % | {res["rmse_meas"]:.5f} {res["rmse_val"]:.5f}', flush=True)

sys.stdout = sys.__stdout__
log_handle.close()
