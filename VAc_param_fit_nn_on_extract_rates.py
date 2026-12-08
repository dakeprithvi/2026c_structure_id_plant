# [depends] %LIB%/VAc_struct_lib.py
# [depends] %LIB%/VAc_struct_lib_rates.py
# [depends] VAc_meas.pickle
# [depends] VAc_param_fit_extract_rates_guess.pickle
# [depends] VAc_collect_param_fit_extract_rates.pickle
# [depends] %LIB%/utils.py

import sys, os, jax, optax, time
sys.path.append('lib/')
import numpy as np
import VAc_struct_lib as _bbox_mod
from VAc_struct_lib import (learning_dict, rate_1, rate_2, dum_input_1, dum_input_2)
from VAc_struct_lib_rates import learning_dict as learning_dict_rates
from utils import PickleTool
import jax.numpy as jnp
# ensure some high-level settings for JAX. The NN modules set
# param_dtype=float64 at their Dense layers, so nvec is float64 from init and
# stays float64 throughout (no later promotion needed for the LBFGS phases).
os.environ['JAX_PLATFORMS'] = 'cpu'
from jax import config
config.update("jax_enable_x64", True)

safe_run = None
noise = False
epoch_budget = 100   # polishing epochs (ODE-based fit warm-started from the direct fit), noise case only

# --- Seeding ---
init_noise = True   # vary nvec initialization across MC iterations
alg_noise  = False  # fix Adam batching across MC iterations
dat_noise  = False  # fix measurement noise across MC iterations

# --- MC configuration ---
# Usage: python VAc_param_fit_nn_on_extract_rates.py <case_type> <mc_iter> [noise] [lam]
#   noise: 0/1 picks the noise-free / 1 % noise extraction, lam: its regularization weight
case_type = sys.argv[1] if len(sys.argv) > 1 else 'test'
mc_iter   = int(sys.argv[2]) if len(sys.argv) > 2 else 0
if len(sys.argv) > 3:
    noise = bool(int(sys.argv[3]))
lam = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
noise_tag = 'noise' if noise else 'nonoise'
lam_tag = f'lam{lam:g}'

os.makedirs('log', exist_ok=True)
# each (case, mc_iter, noise, lam) run writes its own pickle here so parallel jobs never collide
os.makedirs('pickle', exist_ok=True)

# log file per iteration
log_file_base = os.path.basename(__file__).replace('.py', '')
log_handle = open(f'log/{log_file_base}_{case_type}_{mc_iter}_{noise_tag}_{lam_tag}.txt', 'w')
sys.stdout = log_handle

print(f'MC iteration: {mc_iter}, case_type: {case_type}, noise: {noise}, lam: {lam:g}', flush=True)

init_key = np.random.RandomState(mc_iter if init_noise else 0)
alg_key  = np.random.RandomState(mc_iter if alg_noise  else 0)
dat_key  = np.random.RandomState(mc_iter if dat_noise  else 0)

# print the experiment configuration
print(f'init_noise: {init_noise}, alg_noise: {alg_noise}, dat_noise: {dat_noise}', flush=True)
print(f'init_key check: {np.random.RandomState(mc_iter if init_noise else 0).normal(size=3)}', flush=True)
print(f'alg_key check:  {np.random.RandomState(mc_iter if alg_noise  else 0).permutation(5)}', flush=True)
print(f'dat_key check:  {np.random.RandomState(mc_iter if dat_noise  else 0).normal(size=3)}', flush=True)

# pick the right case for training
data_meas = PickleTool.load('VAc_meas.pickle', 'read')
data_guess = PickleTool.load('VAc_param_fit_extract_rates_guess.pickle', 'read')
data_ex = PickleTool.load('VAc_collect_param_fit_extract_rates.pickle', 'read')[case_type][noise_tag][lam]
data = data_meas[case_type]

# data preparation
val_index = data['val_index']
meas_t  = data['time'][:val_index]
meas_c0 = data['meas'][0, :]
meas    = data['meas'][:val_index]
meas    = meas + meas * 0. * dat_key.normal(size=meas.shape)
val_t   = data['time'][val_index:]
val_c0  = data['meas'][val_index, :]
val     = data['meas'][val_index:]
num_of_batch = int(data['train_jumps'])
clean_meas = data['clean_meas'][:val_index]
clean_val  = data['clean_meas'][val_index:]

# batch creation
meas_batch = jnp.array([i for i in jnp.split(meas, num_of_batch, axis=0)])
eps = 1e-5
meas_batch = jnp.clip(meas_batch, min=0.0, max=jnp.inf) + eps
t_batch = jnp.array([i for i in jnp.split(meas_t, num_of_batch, axis=0)])
meas_c0_batch = meas_batch[:, 0, :]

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
params['Qmeas']   = data['Q'][:val_index] / params['nt']
params['Qmeas_batch'] = jnp.array([i for i in jnp.split(params['Qmeas'], num_of_batch, axis=0)])
params['weight_q'] = 0

mean_T = np.mean(data['T2'][:val_index])
std_T  = np.std(data['T2'][:val_index]) + 1e-2
params['mean'] = np.mean(data['meas'][:val_index], axis=0)
params['std']  = np.std(data['meas'][:val_index], axis=0)
params['mean'] = np.concatenate((params['mean'], np.array([mean_T])))
params['std']  = np.concatenate((params['std'],  np.array([std_T])))

# get functions from the bbox library and the rates library
solve_ode     = learning_dict['solve_ode']
save_rate     = learning_dict['save_rate']
save_rxn      = learning_dict['save_rxn']
training_step = learning_dict['training_step']
lbfgs_training_step = learning_dict['lbfgs_training_step']
lbfgs_optimizer     = learning_dict['lbfgs_optimizer']
solve_ode_rates = learning_dict_rates['solve_ode']

# nvec3 is set from the extracted-rate stats below
nvec3 = jnp.zeros((2, 2))

# nvec: fully re-initialize NN weights from scratch per mc_iter using init_key-derived JAX PRNGKeys
init_seed = int(init_key.randint(0, 2**31))
nvec1 = rate_1.init(jax.random.PRNGKey(init_seed),     dum_input_1)
nvec2 = rate_2.init(jax.random.PRNGKey(init_seed + 1), dum_input_2)
nvec  = (nvec1, nvec2, nvec3)
print(f'init_seed: {init_seed}', flush=True)

# --- Self-consistency: regenerate the measurements from the SAME ODE solver ---
params['rate_select'] = jnp.array([0.0])
sim = solve_ode(nvec, meas_c0, data['time'], params)
sim_ys = sim.ys

clean_meas = sim_ys[:val_index]
clean_val  = sim_ys[val_index:]
if noise == False:
    meas    = clean_meas + clean_meas * 0. * dat_key.normal(size=clean_meas.shape)
else:
    meas    = clean_meas + clean_meas * 1e-2 * dat_key.normal(size=clean_meas.shape)
val     = clean_val
meas_c0 = sim_ys[0]
val_c0  = sim_ys[val_index]

# rebuild the training batches from the regenerated measurements
meas_batch = jnp.array([i for i in jnp.split(meas, num_of_batch, axis=0)])
meas_batch = jnp.clip(meas_batch, min=0.0, max=jnp.inf) + eps
meas_c0_batch = meas_batch[:, 0, :]

print(f'self-consistent meas regenerated from true-rate ODE solve; '
      f'meas: {meas.shape}, val: {val.shape}', flush=True)

# --- Reconciled (smoothed) states: each step response re-solved with its extracted rates
# (rate_select 1 of the rates library) from the same first measurement the extraction started from ---
params_rates = dict(params)
params_rates['rate_select'] = jnp.array([1.0])
dat_guess = data_guess[noise_tag]
params_rates['rscale'] = jnp.array([dat_guess['r1_scale'], dat_guess['r2_scale']])
rate_batch = data_ex['rate_batch']
for batch_idx in range(num_of_batch):
    reconciled_conc_i = solve_ode_rates(rate_batch[batch_idx] / params_rates['rscale'], meas_c0_batch[batch_idx],
                            t_batch[batch_idx], params_rates).ys
    if batch_idx == 0:
        reconciled_conc = reconciled_conc_i
    else:
        reconciled_conc = jnp.concatenate((reconciled_conc, reconciled_conc_i), axis=0)
print(f'reconciled states: {reconciled_conc.shape}, rel. RMS vs meas: {jnp.sqrt(jnp.mean(jnp.square((reconciled_conc - meas) / meas))):.4g}', flush=True)

# restore the NN rate model for the fit
params['rate_select'] = jnp.array([2.0])


# ------------------------------------------------------------------
# Direct reaction-rate training on the EXTRACTED rates (two-step workflow).
# Fit the NN rate heads to the rates extracted by VAc_param_fit_extract_rates.py,
# evaluated at the reconciled states. nvec3 (the affine denorm mean/scale) is
# seeded from the extracted-rate stats and FROZEN; only the
# NN weights (nvec1, nvec2) move during training.
# ------------------------------------------------------------------
temp_meas = params['T'][:val_index]
temp_val  = params['T'][val_index:]
keys = ['rtee', 'rtea', 'rta', 'rtw', 'rtv', 'rto', 'rtc',
        'rnee', 'rnea', 'rna', 'rnw', 'rnv', 'rno', 'rnc']

epoch_rxn_adamw = 5000   # Stage 0a: AdamW steps on the rxn-rate loss
epoch_rxn_lbfgs = 5000    # Stage 0b: LBFGS fine-tune steps on the same loss
lr_rxn          = 1e-2

# extracted rates over the measurement trajectory are the (fixed) regression targets
r1 = rate_batch[:, :, 0].reshape(-1)
r2 = rate_batch[:, :, 1].reshape(-1)
r1_mean, r1_std = r1.mean(), r1.std()
r2_mean, r2_std = r2.mean(), r2.std()

r1ind_mean, r1ind_std = jnp.log10(r1_mean), jnp.log10(r1_std)
r2ind_mean, r2ind_std = jnp.log10(r2_mean), jnp.log10(r2_std)

nvec_mean_std = jnp.array([[r1ind_mean, r1ind_std],
                    [r2ind_mean, r2ind_std]])

print(f'nvec3 seed from extracted-rate stats (log10):\n{nvec_mean_std}', flush=True)
nvec = (nvec[0], nvec[1], nvec_mean_std)

optimizer = optax.adamw(learning_rate=lr_rxn)
opt_state = optimizer.init(nvec)

@jax.jit
def loss_rxn(nvec, meas, temp_meas, params):
    _, _, rn1, rn2 = save_rxn(nvec, meas, temp_meas, params)
    # don't use the calculated true rates at reconciled concs rather use the extracted rates as targets
    # replace, bad coding but works for now (r1, r2 are outside the function scope)
    rt1, rt2 = r1, r2
    # normalize
    rtn1, rnn1 = (rt1 - r1_mean) / r1_std, (rn1 - r1_mean) / r1_std
    rtn2, rnn2 = (rt2 - r2_mean) / r2_std, (rn2 - r2_mean) / r2_std
    # get mean difference
    err = jnp.mean(jnp.square(rtn1 - rnn1)) + jnp.mean(jnp.square(rtn2 - rnn2))
    return err

@jax.jit
def training_rxn_step(nvec, meas, temp_meas, params, opt_state):
    grad_fn = jax.value_and_grad(loss_rxn)
    loss, grad = grad_fn(nvec, meas, temp_meas, params)
    g1, g2, g3 = grad
    # no update to nvec2 required
    g3 = jnp.zeros_like(g3)
    grad = (g1, g2, g3)
    updates, opt_state = optimizer.update(grad, opt_state, nvec)
    u1, u2, u3 = updates
    updates = (u1, u2, jnp.zeros_like(u3))
    nvec = optax.apply_updates(nvec, updates)
    return nvec, opt_state, loss

# --- Stage 0a: AdamW on the rxn-rate loss ---
loss_per_epoch = []
tic = time.time()
for step in range(epoch_rxn_adamw):
    # use the reconciled states 
    nvec, opt_state, loss = training_rxn_step(nvec, reconciled_conc, temp_meas, params, opt_state)
    loss_per_epoch.append(loss)
    if step % 100 == 0:
        print(f'[rxn-adam]  Epoch: {step}, Loss: {loss:.6f}', flush=True)

# --- Stage 0b: LBFGS fine-tune on the SAME rxn-rate loss ---
# loss_rxn is a pointwise rate regression (no ODE solve) with FIXED targets,
# so LBFGS here is cheap and well-conditioned. nvec is float64 throughout
# (param_dtype=float64 at init), matching the float64 grads the zoom line
# search requires. nvec3 stays frozen, matching Stage 0a.
rxn_lbfgs_opt = optax.lbfgs()
lbfgs_state = rxn_lbfgs_opt.init(nvec)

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

for step in range(epoch_rxn_lbfgs):
    nvec, lbfgs_state, loss = lbfgs_rxn_step(nvec, reconciled_conc, temp_meas, params, lbfgs_state)
    loss_per_epoch.append(loss)
    if step % 20 == 0:
        print(f'[rxn-lbfgs] Epoch: {step}, Loss: {loss:.6f}', flush=True)
toc = time.time()
rxn_training_time = (toc - tic) / 60  # minutes

# also print the rmse error for rates: NN rates vs true rates at the (noise-free) training states
rt1, rt2, rn1, rn2 = save_rxn(nvec, clean_meas, temp_meas, params)
rmse_r1_true = 100 * jnp.sqrt(jnp.mean((rn1 - rt1) ** 2)) / jnp.mean(jnp.abs(rt1))
rmse_r2_true = 100 * jnp.sqrt(jnp.mean((rn2 - rt2) ** 2)) / jnp.mean(jnp.abs(rt2))

# NN rates at the reconciled states, for the parity against the extracted rates (the training targets)
_, _, rn1_reconciled, rn2_reconciled = save_rxn(nvec, reconciled_conc, temp_meas, params)
# rmse error for rates: NN rates vs extracted rates (the fit to the training targets)
rmse_r1_extracted = 100 * jnp.sqrt(jnp.mean((rn1_reconciled - r1) ** 2)) / jnp.mean(jnp.abs(r1))
rmse_r2_extracted = 100 * jnp.sqrt(jnp.mean((rn2_reconciled - r2) ** 2)) / jnp.mean(jnp.abs(r2))

# --- save the direct-training result to its own pickle ---
direct_data = {}
direct_data['mc_iter']  = mc_iter
direct_data['lam']      = lam
direct_data['nvec']     = nvec
direct_data['loss_rxn'] = loss_per_epoch
direct_data['mean']     = params['mean'].reshape(-1, 1)
direct_data['std']      = params['std'].reshape(-1, 1)
# reconciled states (smoothed) from the extracted rates, used for the direct training
direct_data['reconciled_conc']      = reconciled_conc
# parity 1: extracted rates (targets) vs NN rates, both at the reconciled states
direct_data['r1_extracted']    = r1
direct_data['r2_extracted']    = r2
direct_data['rn1_reconciled']  = rn1_reconciled
direct_data['rn2_reconciled']  = rn2_reconciled
# parity 2: true vs NN rates at the training states are the rt*_meas / rn*_meas keys below
meas_pred = solve_ode(nvec, meas_c0, meas_t[:safe_run], params)
val_pred  = solve_ode(nvec, val_c0,  val_t[:safe_run],  params)
direct_data['meas_pred'] = meas_pred.ys
direct_data['val_pred']  = val_pred.ys
direct_data['rmse_meas'] = jnp.sqrt(jnp.mean(jnp.square((meas[:safe_run, :] - meas_pred.ys) / params['mean'][:7])))
direct_data['rmse_val']  = jnp.sqrt(jnp.mean(jnp.square((val[:safe_run, :]  - val_pred.ys)  / params['mean'][:7])))
direct_data['rmse_r1_true'] = rmse_r1_true
direct_data['rmse_r2_true'] = rmse_r2_true
direct_data['rmse_r1_extracted'] = rmse_r1_extracted
direct_data['rmse_r2_extracted'] = rmse_r2_extracted
direct_data['training_time'] = rxn_training_time
for k, value in zip(keys, save_rate(nvec, clean_meas, temp_meas, params)):
    direct_data[k + '_meas'] = value
for k, value in zip(keys, save_rate(nvec, clean_val, temp_val, params)):
    direct_data[k + '_val'] = value
PickleTool.save(direct_data, f'pickle/{log_file_base}_{case_type}_{mc_iter}_{noise_tag}_{lam_tag}.pickle')

print(f'\n[rxn] training time (min): {rxn_training_time}', flush=True)
print(f'[rxn] RMSE meas: {direct_data["rmse_meas"]}', flush=True)
print(f'[rxn] RMSE val:  {direct_data["rmse_val"]}', flush=True)
print(f'[rxn] vs true rates (clean_meas):            rmse_r1_true: {rmse_r1_true:.2f} %, rmse_r2_true: {rmse_r2_true:.2f} %', flush=True)
print(f'[rxn] vs extracted rates (reconciled_conc):  rmse_r1_extracted: {rmse_r1_extracted:.2f} %, rmse_r2_extracted: {rmse_r2_extracted:.2f} %', flush=True)
print(f'[rxn] nvec3 (recovered mean/std): {10 ** nvec[2]}', flush=True)

# ------------------------------------------------------------------
# Polishing (noise case only): short ODE-based fit to the measured concentrations, warm-started from the
# direct fit above (the final full dynamic parameter estimation step of Winz, Fromme & Engell 2023, without
# anchoring to the direct-fit weights). Same loop as the main training of VAc_param_fit_nn_param_noise.py.
# Saved in the same pickle under the entry 'polished'.
# ------------------------------------------------------------------
if noise:
    tic = time.time()
    loss_container = []
    lossv_container = []
    best_loss = jnp.inf
    patience = 8000 # we use fixed epoch budget approach
    counter = 0
    strategy = [5, 5] # number of mini-batches per epoch.
    steps_strategy = epoch_budget // 2
    batch_size = strategy[0]
    lr = 5e-2
    epochs = epoch_budget
    optimizer = optax.adamw(learning_rate=lr)
    _bbox_mod.optimizer = optimizer   # propagate lr into training_step's closure
    opt_state = optimizer.init(nvec)
    all_bind = jnp.arange(num_of_batch)   # full-batch index set for the LBFGS phase
    lbfgs_active = False
    patience_exceed = []
    best_nvec = []
    patience_violations = 0
    max_violations = 3

    for step in range(epochs):
        if step > steps_strategy - 1:
            batch_size = strategy[1]
            if not lbfgs_active:   # switch AdamW -> LBFGS at the halfway point
                opt_state = lbfgs_optimizer.init(nvec)
                lbfgs_active = True
                print(f'Switching to LBFGS optimizer at epoch {step}', flush=True)
        if lbfgs_active:
            nvec, opt_state, loss = lbfgs_training_step(nvec, meas_c0_batch, t_batch,
                                                        meas_batch, opt_state, params, all_bind)
            loss_container.append(loss)
        else:
            bind = jnp.array(alg_key.permutation(num_of_batch)).reshape(-1, num_of_batch // batch_size)
            loss_per_epoch = []
            for i in range(bind.shape[0]):
                nvec, opt_state, loss = training_step(nvec, meas_c0_batch, t_batch, meas_batch,
                                                      opt_state, params, bind[i, :])
                loss_per_epoch.append(loss)
            loss_container.append(jnp.mean(jnp.array(loss_per_epoch)))
        print(f'Epoch: {step}, Loss: {loss_container[-1]:.6f}', flush=True)
        val_pred = solve_ode(nvec, val_c0, val_t[:100], params)
        mse_val = float(jnp.mean(jnp.square(val[:100, :] - val_pred.ys)))
        lossv_container.append(mse_val)
        if mse_val < best_loss:
            best_loss = mse_val
            best_nvec.append(nvec)
            counter = 0
        else:
            counter += 1
        print(f'best_val_loss: {best_loss:.6f}')
        if counter > patience:
            print('Ran out of patience \n logging and continuing training', flush=True)
            patience_exceed.append(step)
            counter = 0
            patience_violations += 1
            if patience_violations > max_violations:
                print('Too many patience violations', flush=True)
                break

    toc = time.time()
    best_save_nvec = best_nvec[-1]
    training_time = (toc - tic) / 60

    # test fit on meas and val
    meas_pred = solve_ode(nvec, meas_c0, meas_t[:safe_run], params)
    val_pred  = solve_ode(nvec, val_c0,  val_t[:safe_run],  params)

    rmse_meas = jnp.sqrt(jnp.mean(jnp.square((meas[:safe_run, :] - meas_pred.ys) / params['mean'][:7])))
    rmse_val  = jnp.sqrt(jnp.mean(jnp.square((val[:safe_run, :]  - val_pred.ys)  / params['mean'][:7])))

    # NN rates vs true rates at the (noise-free) training states
    rt1, rt2, rn1, rn2 = save_rxn(nvec, clean_meas, temp_meas, params)
    rmse_r1_true = 100 * jnp.sqrt(jnp.mean((rn1 - rt1) ** 2)) / jnp.mean(jnp.abs(rt1))
    rmse_r2_true = 100 * jnp.sqrt(jnp.mean((rn2 - rt2) ** 2)) / jnp.mean(jnp.abs(rt2))

    polished = {}
    polished['epoch_budget']  = epoch_budget
    polished['nvec']          = nvec
    polished['best_nvec']     = best_save_nvec
    polished['loss']          = loss_container
    polished['loss_v']        = lossv_container
    polished['meas_pred']     = meas_pred.ys
    polished['val_pred']      = val_pred.ys
    polished['rmse_meas']     = rmse_meas
    polished['rmse_val']      = rmse_val
    polished['rmse_r1_true']  = rmse_r1_true
    polished['rmse_r2_true']  = rmse_r2_true
    polished['training_time'] = training_time
    for k, value in zip(keys, save_rate(nvec, clean_meas, temp_meas, params)):
        polished[k + '_meas'] = value
    for k, value in zip(keys, save_rate(nvec, clean_val, temp_val, params)):
        polished[k + '_val'] = value
    # same pickle as the direct fit, now with the polished model added
    direct_data['polished'] = polished
    PickleTool.save(direct_data, f'pickle/{log_file_base}_{case_type}_{mc_iter}_{noise_tag}_{lam_tag}.pickle')

    print(f'\n[polish] training time (min): {training_time}', flush=True)
    print(f'[polish] RMSE meas: {rmse_meas}', flush=True)
    print(f'[polish] RMSE val:  {rmse_val}', flush=True)
    print(f'[polish] vs true rates (clean_meas): rmse_r1_true: {rmse_r1_true:.2f} %, rmse_r2_true: {rmse_r2_true:.2f} %', flush=True)

sys.stdout = sys.__stdout__
log_handle.close()
