# [depends] %LIB%/VAc_struct_lib_rates.py
# [depends] VAc_param_fit_extract_rates_guess.pickle
# [depends] VAc_meas.pickle
# [depends] %LIB%/utils.py

import sys, os, jax, time
sys.path.append('lib/')
import numpy as np
from VAc_struct_lib_rates import learning_dict, reaction_rate_true
from utils import PickleTool
import jax.numpy as jnp
# ensure some high-level settings for JAX. The NN modules set
# param_dtype=float64 at their Dense layers, so nvec is float64 from init and
# stays float64 throughout (no later promotion needed for the LBFGS phases).
os.environ['JAX_PLATFORMS'] = 'cpu'
from jax import config
config.update("jax_enable_x64", True)

noise = False

# --- configuration ---
# Usage: python VAc_param_fit_extract_rates.py <case_type> [noise] [lam]
#   noise: 0/1 (defaults to the module flag above), lam: regularization weight (default 1e-4)
case_type = sys.argv[1] if len(sys.argv) > 1 else 'test'
if len(sys.argv) > 2:
    noise = bool(int(sys.argv[2]))
lam = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-4
noise_tag = 'noise' if noise else 'nonoise'
lam_tag = f'lam{lam:g}'

os.makedirs('log', exist_ok=True)
# each (case, noise, lam) run writes its own pickle here so parallel jobs never collide
os.makedirs('pickle', exist_ok=True)

# log file per run
log_file_base = os.path.basename(__file__).replace('.py', '')
log_handle = open(f'log/{log_file_base}_{case_type}_{noise_tag}_{lam_tag}.txt', 'w')
sys.stdout = log_handle

print(f'case_type: {case_type}, noise: {noise}, lam: {lam:g}', flush=True)

# fixed measurement-noise realization
dat_key = np.random.RandomState(0)
print(f'dat_key check:  {np.random.RandomState(0).normal(size=3)}', flush=True)

# pick the right case for training
data_meas = PickleTool.load('VAc_meas.pickle', 'read')
data_guess = PickleTool.load('VAc_param_fit_extract_rates_guess.pickle', 'read')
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

rate_stats = {'r1_mean': data['r1_tilde'].mean(0), 'r1_std': data['r1_tilde'].std(0),
              'r2_mean': data['r2_tilde'].mean(0), 'r2_std': data['r2_tilde'].std(0)}

#params['rscale'] = jnp.array([rate_stats['r1_mean'], rate_stats['r2_mean']])
if noise:
    dat_guess = data_guess['noise']
else:
    dat_guess = data_guess['nonoise']

params['rscale'] = jnp.array([dat_guess['r1_scale'], dat_guess['r2_scale']])
params['lam'] = lam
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

params['rate_select'] = jnp.array([1.0]) 

# now we can extract rates from the measurements
tic = time.time()

for batch_idx in range(num_of_batch):
    print(f'--- batch {batch_idx} ---', flush=True)
    meas_i = meas_batch[batch_idx]
    meas_c0_i = meas_c0_batch[batch_idx]
    tplot_i = t_batch[batch_idx]
    rates_i, num_steps_i, fitting_loss_conc_i, fitting_loss_reg_i, success_i = train_and_get_rates(meas_c0_i, tplot_i, meas_i, params)
    print(f'  success: {bool(success_i)}, LM steps: {int(num_steps_i)}', flush=True)
    print(f'  fitting_loss_conc: {fitting_loss_conc_i:.4g}, fitting_loss_reg: {fitting_loss_reg_i:.4g}', flush=True)
    # add to rate_batch for later saving
    if batch_idx == 0:
        rate_batch = rates_i[None, :, :]
        success_batch = jnp.array([success_i])
        num_steps_batch = jnp.array([num_steps_i])
        fitting_loss_conc_batch = jnp.array([fitting_loss_conc_i])
        fitting_loss_reg_batch = jnp.array([fitting_loss_reg_i])
    else:
        rate_batch = jnp.concatenate((rate_batch, rates_i[None, :, :]), axis=0)
        success_batch = jnp.concatenate((success_batch, jnp.array([success_i])), axis=0)
        num_steps_batch = jnp.concatenate((num_steps_batch, jnp.array([num_steps_i])), axis=0)
        fitting_loss_conc_batch = jnp.concatenate((fitting_loss_conc_batch, jnp.array([fitting_loss_conc_i])), axis=0)
        fitting_loss_reg_batch = jnp.concatenate((fitting_loss_reg_batch, jnp.array([fitting_loss_reg_i])), axis=0)

toc = time.time()
training_time = (toc - tic) / 60
print(f'--- total time for {num_of_batch} batches: {training_time/60:.4g} hrs ---', flush=True)

# save the rates by flattening
rate_batch_flat = rate_batch.reshape(-1, 2)
# solve one more time to get the final predicted concentrations for the whole time series
meas_pred = solve_ode(rate_batch_flat / params['rscale'], meas_c0, meas_t, params)
rmse_meas = jnp.sqrt(jnp.mean(jnp.square((meas - meas_pred.ys) / params['mean'][:7])))

# also print the rmse error for rates: true rates at the regenerated (noise-free) training states
r_true = jax.vmap(lambda c, T: reaction_rate_true(*c, params['R'], T, params, None))(
    clean_meas, jnp.asarray(params['T'][:val_index]))
r1_meas = r_true[:, 0]
r2_meas = r_true[:, 1]

r1_pred = rate_batch_flat[:, 0]
r2_pred = rate_batch_flat[:, 1]

# relative rmse in % (normalized by the mean absolute true rate)
rmse_r1 = 100 * jnp.sqrt(jnp.mean((r1_pred - r1_meas) ** 2)) / jnp.mean(jnp.abs(r1_meas))
rmse_r2 = 100 * jnp.sqrt(jnp.mean((r2_pred - r2_meas) ** 2)) / jnp.mean(jnp.abs(r2_meas))

data = {}
data['meas'] = meas
data['meas_pred'] = meas_pred.ys
data['meas_t'] = meas_t
data['mean'] = params['mean'].reshape(-1, 1)
data['std'] = params['std'].reshape(-1, 1)
data['rate_batch'] = rate_batch
data['rmse_meas'] = rmse_meas
data['r1_meas'] = r1_meas
data['r2_meas'] = r2_meas
data['r1_pred'] = r1_pred
data['r2_pred'] = r2_pred
data['rmse_r1'] = rmse_r1
data['rmse_r2'] = rmse_r2
data['success_batch'] = success_batch
data['num_steps_batch'] = num_steps_batch
data['training_time'] = training_time
data['lam'] = lam
data['delta'] = params['delta']
data['fitting_loss_conc_batch'] = fitting_loss_conc_batch
data['fitting_loss_reg_batch'] = fitting_loss_reg_batch

# average of fitting_loss_conc_batch and fitting_loss_reg_batch
data['fitting_loss_conc'] = jnp.mean(fitting_loss_conc_batch)
data['fitting_loss_reg'] = jnp.mean(fitting_loss_reg_batch)

# save the data to a pickle file
PickleTool.save(data, f'pickle/{log_file_base}_{case_type}_{noise_tag}_{lam_tag}.pickle')

print(f'  rmse_meas: {rmse_meas:.4g}', flush=True)
print(f'  rmse_r1: {rmse_r1:.2f} %, rmse_r2: {rmse_r2:.2f} %', flush=True)
print(f'  fitting_loss_conc: {data["fitting_loss_conc"]:.4g}, fitting_loss_reg: {data["fitting_loss_reg"]:.4g}', flush=True)

sys.stdout = sys.__stdout__
log_handle.close()