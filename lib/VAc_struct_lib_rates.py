import jax, interpax, diffrax
import optimistix as optx
import jax.numpy as jnp
import numpy as np
from functools import partial
from diffrax import diffeqsolve, ODETerm, SaveAt, PIDController, Kvaerno3
jax.config.update("jax_enable_x64", True)
import os
os.environ['JAX_PLATFORMS'] = 'cpu'

SOLVER = Kvaerno3()
MAX_STEPS = int(1e6)
STEPSIZE_CONTROLLER = PIDController(rtol=1e-5, atol=1e-5)
MAX_STEPS_LM = 500

# This py file is meant to be a library of functions to be used for 
# different structuring problems. Since JAX uses functional programming,
# we define all variations of function here and call them in main script.

# Interpolator to get the control inputs
def get_controls(t, params):
    extrap = params['extrap']
    time = params['time']
    nEe = params['NEe']
    nA = params['NA']
    nO = params['NO']
    nW = params['NW']
    nV = params['NV']
    nC = params['NC']
    alpha = params['alpha']
    beta = params['beta']
    T = params['T']
    nt = params['nt']
    method = 'nearest'
    nEei = interpax.interp1d(t, time, nEe, method=method, extrap=extrap)
    nAi = interpax.interp1d(t, time, nA, method=method, extrap=extrap)
    nOi = interpax.interp1d(t, time, nO, method=method, extrap=extrap)
    nWi = interpax.interp1d(t, time, nW, method=method, extrap=extrap)
    nVi = interpax.interp1d(t, time, nV, method=method, extrap=extrap)
    nCi = interpax.interp1d(t, time, nC, method=method, extrap=extrap)
    alphai = interpax.interp1d(t, time, alpha, method=method, extrap=extrap)
    betai = interpax.interp1d(t, time, beta, method=method, extrap=extrap)
    Ti = interpax.interp1d(t, time, T, method=method, extrap=extrap)
    return nEei/nt, nAi/nt, nOi/nt, nWi/nt, nVi/nt, nCi/nt, alphai, betai, Ti


def reaction_rate_true(cee, cea, ca, cw, cv, co, cc, R, T, params, nvec):
    operands = (cee, cea, ca, cw, cv, co, cc, R, T)
    
    def current_branch(op):
        cee, cea, ca, cw, cv, co, cc, R, T = op
        r1 = 3.73 * 0.7e-7 * jnp.exp(-2.7 * 15e3 / R * (1.0 / T - 1.0 / 450.0)) * cee**1.1 * co**1.1 * ca
        r2 = 3.73 * 5.1e-7 * jnp.exp(-2.5 * 21e3 / R * (1.0 / T - 1.0 / 450.0)) * cee * co
        return r1, r2

    def aiche_branch(op):
        cee, cea, ca, cw, cv, co, cc, R, T = op
        pee = R * T * cee / 1000.0
        pa  = R * T * ca  / 1000.0
        po  = R * T * co  / 1000.0
        r1 = 0.7e-4 * jnp.exp(-15e3 / R / T) * pee**0.35 * po**0.20 * pa
        r2 = 5.1e-3 * jnp.exp(-21e3 / R / T) * (jnp.exp(-0.004 * pee) - jnp.exp(-10.0 * pee)) * po**0.85
        return r1, r2
    
    r1, r2 = jax.lax.switch(params["case"], [current_branch, aiche_branch], operands)
    r = jnp.array([r1, r2])
    return r


# true rate laws
def rate_true(cee, cea, ca, cw, cv, co, cc, R, T, params, nvec):
    r = reaction_rate_true(cee, cea, ca, cw, cv, co, cc, R, T, params, nvec)
    vT = jnp.array([[-1, -1],
                    [0, 0],
                    [-1, 0], 
                    [1, 2],
                    [1, 0],
                    [-0.5, -3],
                    [0, 2]], dtype=jnp.float64)
    r = vT @ r
    ree = r[0]
    rea = r[1]
    ra = r[2]
    rw = r[3]
    rv = r[4]
    ro = r[5]
    rc = r[6]
    return ree, rea, ra, rw, rv, ro, rc


def reaction_rate_r(t, r, tplot, params):
    # we assume linear order hold between the knots.
    # didn't observe much gains from using higher order holds like cubic splines
    r = interpax.interp1d(t, tplot, r, method='linear', extrap=True)
    return r * params['rscale']



# reaction rates from the knots, mapped to the species
def rate_r(t, r, tplot, params):
    r = reaction_rate_r(t, r, tplot, params)
    vT = jnp.array([[-1, -1],
                    [0, 0],
                    [-1, 0], 
                    [1, 2],
                    [1, 0],
                    [-0.5, -3],
                    [0, 2]], dtype=jnp.float64)
    r = vT @ r
    ree = r[0]
    rea = r[1]
    ra = r[2]
    rw = r[3]
    rv = r[4]
    ro = r[5]
    rc = r[6]
    return ree, rea, ra, rw, rv, ro, rc


@jax.jit
def ode(t, y, args):
    r, tplot, params = args
    Nfee, Nfa, Nfo, Nfw, Nfv, Nfc, alpha, beta, T = get_controls(t, params)
    P = params['P']
    R = params['R']
    Vr = params['Vr']
    e = params['e']
    pcat = params['pcat']
    mu = params['mu']
    At = params['At']
    l = params['l']
    constQ = params['constQ']
    cee = y.at[0].get()
    cea = y.at[1].get()
    ca = y.at[2].get()
    cw = y.at[3].get()
    cv = y.at[4].get()
    co = y.at[5].get()
    cc = y.at[6].get()

    recycled = alpha * (cee + cea + co + (1 - mu) * cc) + beta * ca

    NFee = Nfee
    NFea = 0.001 * NFee
    NFa = Nfa
    NFo = Nfo
    NFw = Nfw
    NFv = Nfv
    NFc = Nfc

    cs = (cee, cea, ca, cw, cv, co, cc, R, T, params, None)

    rs = jax.lax.cond(
        params['rate_select'][0] == 0.0, 
        lambda cs: rate_true(*cs),  
        lambda cs: rate_r(t, r, tplot, params), cs)

    ree = rs[0]
    rea = rs[1]
    ra = rs[2]
    rw = rs[3]
    rv = rs[4]
    ro = rs[5]
    rc = rs[6]

    sum_Rj = (ree + rea + ra + ro + rw + rv + rc)

    N1_sum = (NFee + NFea + NFa + NFo + NFw + NFv + NFc)
    num = N1_sum + constQ * pcat * R * (At * l) * recycled * (T * sum_Rj / P)
    denom = P/R/T - recycled
    Qf = num / denom
    Q = Qf + pcat * R * (At * l) * (T * sum_Rj / P)

    N2ee = NFee + Q * alpha * cee
    N2ea = NFea + Q * alpha * cea
    N2a = NFa + Q * beta * ca
    N2o = NFo + Q * alpha * co
    N2w = NFw
    N2v = NFv
    N2c = NFc + Q * alpha * (1 - mu) * cc

    dcee = (1 / Vr * (N2ee - Q * cee) + pcat * ree) / e
    dcea = (1 / Vr * (N2ea - Q * cea) + pcat * rea) / e
    dca = (1 / Vr * (N2a - Q * ca) + pcat * ra) / e
    dcw = (1 / Vr * (N2w - Q * cw) + pcat * rw) / e
    dcv = (1 / Vr * (N2v - Q * cv) + pcat * rv) / e
    dco = (1 / Vr * (N2o - Q * co) + pcat * ro) / e
    dcc = (1 / Vr * (N2c - Q * cc) + pcat * rc) / e

    return jnp.array([dcee, dcea, dca, dcw, dcv, dco, dcc])

#ode solver
@jax.jit
def solve_ode(r, y0, tplot, params):
    dt0 = params['dt0']
    t_start = tplot[0]
    t_end = tplot[-1]
    saveat = SaveAt(ts=tplot)
    # r(t) is piecewise linear, so its derivative jumps at every knot: make every knot a step endpoint
    stepsize_controller = diffrax.ClipStepSizeController(STEPSIZE_CONTROLLER, step_ts=tplot)
    sol = diffeqsolve(ODETerm(ode), solver=SOLVER, t0=t_start, t1=t_end, y0=y0, dt0=dt0,
                      saveat=saveat, stepsize_controller=stepsize_controller,
                      max_steps=MAX_STEPS, args=(r, tplot, params), adjoint=diffrax.ForwardMode())
    return sol


@jax.jit
def sqrt_huber(x, delta):
    # hub(x) = (sqrt(1 + (x/delta)^2) - 1) / (sqrt(1 + 1/delta^2) - 1)
    # let denom = (sqrt(1 + 1/delta^2) - 1)
    # let nom_minus_one = sqrt(1 + (x/delta)^2)
    # hub(x) = (nom_minus_one - 1) / denom
    # hub(x) = (nom_minus_one^2 - 1) / (denom * (nom_minus_one + 1))
    # substituting the expressions back,
    # hub(x) = (1 + (x/delta)^2 - 1) / (denom * (sqrt(1 + (x/delta)^2) + 1))
    # hub(x) = (x/delta)^2 / (denom * (sqrt(1 + (x/delta)^2) + 1))
    # sqrt_huber(x) = x/ (delta * sqrt(denom * (sqrt(1 + (x/delta)^2) + 1)))
    # rationalization helps to avoid the derivative from blowing up at x=0
    # Why we doing this? Because we wrote the code such that we require the sqrt of hub. 
    # we could have avoided that.
    denom = jnp.sqrt(1 + 1 / delta ** 2) - 1
    return x / (delta * jnp.sqrt(jnp.sqrt(1 + (x / delta) ** 2) + 1) * jnp.sqrt(denom))


@jax.jit
def residuals(r, args):
    y0, tplot, meas, params = args
    pred = solve_ode(r, y0, tplot, params).ys
    error = (pred - meas) / params['std'][:7]
    # Winz et al. (eq. 10) penalize the difference rather than the absolute value of knots.
    reg = sqrt_huber(r[1:] - r[:-1], params['delta'])
    error_res = error / jnp.sqrt(error.size)
    # remember following will get squared in the loss function.
    reg_res = jnp.sqrt(params['lam'] / reg.size) * reg
    return error_res, reg_res


# Levenberg-Marquardt (regularized gauss-newton step)
@jax.jit
def train_and_get_rates(y0, tplot, meas, params):
    rknots = jnp.ones((len(tplot), 2))
    args = (y0, tplot, meas, params)
    # the outer solve cannot be more precise than the inner solve
    solver = optx.LevenbergMarquardt(rtol=1e-4, atol=1e-6, verbose=False)
    # use LM rather than LBFGS because the problem is small and LM is more robust to poor initial guesses
    sol = optx.least_squares(residuals, solver, rknots, args=args, max_steps=MAX_STEPS_LM, throw=False)
    error_res, reg_res = residuals(sol.value, args)
    fitting_loss_conc = jnp.sum(error_res ** 2)
    fitting_loss_reg_with_lam_multiplied = jnp.sum(reg_res ** 2)
    fitting_loss_reg = fitting_loss_reg_with_lam_multiplied / params['lam']
    success = sol.result == optx.RESULTS.successful
    # return the exact rates rather than the scaled rates
    exact_rates = sol.value * params['rscale']
    return exact_rates, sol.stats['num_steps'], fitting_loss_conc, fitting_loss_reg, success


@jax.jit
def residuals_rscale_guess(r, args):
    y0, tplot, meas, params = args
    rguess = jnp.ones((len(tplot), 2)) * (10 ** r)
    pred = solve_ode(rguess, y0, tplot, params).ys
    error = (pred - meas) / params['std'][:7]
    error_res = error / jnp.sqrt(error.size)
    return error_res

# use winz et al strategy to get a good initial guess for the rates.
# we use that as a scaling factor rather than an actual guess becasue guess =1 times the scaling factor
# forms the intial guess.

# since solving over the complete training traj is very expensive we solve over small chunks
# and then take an average of the rates to get an idea of the scaling factor.
# works well!
@jax.jit
def train_and_get_rscale_guess(y0, tplot, meas, params):
    # use very small rates as the initial guess
    rguess = jnp.ones((2,)) * -4.0
    args = (y0, tplot, meas, params)
    # the outer solve cannot be more precise than the inner solve
    solver = optx.LevenbergMarquardt(rtol=1e-4, atol=1e-6, verbose=False)
    sol = optx.least_squares(residuals_rscale_guess, solver, rguess, args=args, max_steps=MAX_STEPS_LM, throw=False)
    error_res = residuals_rscale_guess(sol.value, args)
    fitting_loss_conc = jnp.sum(error_res ** 2)
    success = sol.result == optx.RESULTS.successful
    # return the exact rates rather than the scaled rates
    exact_rate_guess = (10 ** sol.value) * params['rscale']
    fitting_loss_reg = 0.0
    return exact_rate_guess, sol.stats['num_steps'], fitting_loss_conc, fitting_loss_reg, success


####### data processing and saving ########

# We next define dictionaries that record the functions we need to call for
# different problems.

learning_dict = {}
learning_dict['train_and_get_rates'] = train_and_get_rates
learning_dict['train_and_get_rscale_guess'] = train_and_get_rscale_guess
learning_dict['solve_ode'] = solve_ode




