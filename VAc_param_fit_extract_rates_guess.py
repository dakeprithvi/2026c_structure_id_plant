# [depends] %LIB%/VAc_struct_lib_rates.py
# [depends] VAc_meas.pickle
# [depends] %LIB%/utils.py

import sys, os, jax, time
sys.path.append('lib/')
import numpy as np
from VAc_struct_lib_rates import learning_dict, reaction_rate_true
from utils import PickleTool
import jax.numpy as jnp
os.environ['JAX_PLATFORMS'] = 'cpu'
from jax import config
config.update("jax_enable_x64", True)

# --- configuration ---
# Usage: python VAc_param_fit_extract_rates_guess.py <case_type>
#   runs the noise-free and the 1 % noise case one after the other
case_type = sys.argv[1] if len(sys.argv) > 1 else 'test'

os.makedirs('log', exist_ok=True)
os.makedirs('pickle', exist_ok=True)

# log file per run
log_file_base = os.path.basename(__file__).replace('.py', '')
log_handle = open(f'log/{log_file_base}.txt', 'w')
sys.stdout = log_handle

print(f'case_type: {case_type}', flush=True)

# fixed measurement-noise realization
dat_key = np.random.RandomState(0)
print(f'dat_key check:  {np.random.RandomState(0).normal(size=3)}', flush=True)

# pick the right case for training
data_meas = PickleTool.load('VAc_meas.pickle', 'read')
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

solve_ode = learning_dict['solve_ode']
train_and_get_rates = learning_dict['train_and_get_rates']
train_and_get_rscale_guess = learning_dict['train_and_get_rscale_guess']

rate_stats = {'r1_mean': data['r1_tilde'].mean(0), 'r1_std': data['r1_tilde'].std(0),
              'r2_mean': data['r2_tilde'].mean(0), 'r2_std': data['r2_tilde'].std(0)}

#params['rscale'] = jnp.array([rate_stats['r1_mean'], rate_stats['r2_mean']])
params['rscale'] = jnp.array([1.0, 1.0])
params['lam'] = 1e-4
params['delta'] = 1.0

# print some useful stuff about the rates
print('r_tilde is tank average it is equal to r_end for a single CSTR')
r1 = np.asarray(data['r1_tilde'])
r2 = np.asarray(data['r2_tilde'])
print(f'--- {case_type} ---')
print(f'  r1: min={r1.min():.4g}  max={r1.max():.4g}  mean={r1.mean():.4g}  std={r1.std():.4g}')
print(f'  r2: min={r2.min():.4g}  max={r2.max():.4g}  mean={r2.mean():.4g}  std={r2.std():.4g}')
print(f'  ratio r1 max/ r1 min: {r1.max()/r1.min():.4g}')
print(f'  ratio r2 max/ r2 min: {r2.max()/r2.min():.4g}')
print(f'  ratio r1/r2: mean={r1.mean()/r2.mean():.4g}  (min={ (r1/r2).min():.4g}  max={(r1/r2).max():.4g})')

# --- Self-consistency: regenerate the measurements from the SAME ODE solver ---
params['rate_select'] = jnp.array([0.0])
# dummy rates
r = jnp.zeros((data['time'].shape[0], 2))
sim = solve_ode(r, meas_c0, data['time'], params)
sim_ys = sim.ys

clean_meas = sim_ys[:val_index]
clean_val  = sim_ys[val_index:]

data = {}

for noise_flag in [True, False]:
    if noise_flag:
        meas    = clean_meas + clean_meas * 1e-2 * dat_key.normal(size=clean_meas.shape)
    else:
        meas    = clean_meas
    val     = clean_val
    meas_c0 = sim_ys[0]
    val_c0  = sim_ys[val_index]

    # rebuild the training batches from the regenerated measurements
    meas_batch = jnp.array([i for i in jnp.split(meas, num_of_batch, axis=0)])
    meas_batch = jnp.clip(meas_batch, min=0.0, max=jnp.inf) + eps
    meas_c0_batch = meas_batch[:, 0, :]

    print(f'self-consistent meas regenerated from true-rate ODE solve; '
        f'meas: {meas.shape}, val: {val.shape}', flush=True)

    params['rate_select'] = jnp.array([1.0]) 

    # now we can extract rates from the measurements
    tic = time.time()

    for batch_idx in range(num_of_batch):
        print(f'--- batch {batch_idx} ---', flush=True)
        meas_i = meas_batch[batch_idx]
        meas_c0_i = meas_c0_batch[batch_idx]
        tplot_i = t_batch[batch_idx]
        rates_i, num_steps_i, fitting_loss_conc_i, fitting_loss_reg_i, success_i = train_and_get_rscale_guess(meas_c0_i, tplot_i, meas_i, params)
        print(f'  success: {bool(success_i)}, LM steps: {int(num_steps_i)}', flush=True)
        print(f'  fitting_loss_conc: {fitting_loss_conc_i:.4g}, fitting_loss_reg: {fitting_loss_reg_i:.4g}', flush=True)
        # add to rate_batch for later saving
        if batch_idx == 0:
            rate_batch = rates_i[None, :]
            success_batch = jnp.array([success_i])
            num_steps_batch = jnp.array([num_steps_i])
        else:
            rate_batch = jnp.concatenate((rate_batch, rates_i[None, :]), axis=0)
            success_batch = jnp.concatenate((success_batch, jnp.array([success_i])), axis=0)
            num_steps_batch = jnp.concatenate((num_steps_batch, jnp.array([num_steps_i])), axis=0)

    toc = time.time()
    training_time = (toc - tic) / 60
    print(f'--- total time for {num_of_batch} batches: {training_time/60:.4g} hrs ---', flush=True)

    # save the rates by flattening
    rate_batch_flat = rate_batch.reshape(-1, 2)

    r1_scale = jnp.mean(rate_batch_flat[:, 0])
    r2_scale = jnp.mean(rate_batch_flat[:, 1])

    if noise_flag:
        noise_tag = 'noise'
    else:
        noise_tag = 'nonoise'
    data[noise_tag] = {}
    data[noise_tag]['mean'] = params['mean'].reshape(-1, 1)
    data[noise_tag]['std'] = params['std'].reshape(-1, 1)
    data[noise_tag]['rate_batch'] = rate_batch
    data[noise_tag]['success_batch'] = success_batch
    data[noise_tag]['num_steps_batch'] = num_steps_batch
    data[noise_tag]['training_time'] = training_time
    data[noise_tag]['delta'] = params['delta']
    data[noise_tag]['r1_scale'] = r1_scale
    data[noise_tag]['r2_scale'] = r2_scale

    print(f'--- r1_scale: {r1_scale:.4g}, r2_scale: {r2_scale:.4g} ---', flush=True)

# save the data to a pickle file
PickleTool.save(data, f'{log_file_base}.pickle')

sys.stdout = sys.__stdout__
log_handle.close()