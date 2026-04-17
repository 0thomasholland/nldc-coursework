"""
Sensitivity of assimilation skill to observation interval.
For each dt_obs in da_p.dt_obs_values, run iEnKS with N_OBS=20 and record RMSE of x1.
"""

import argparse
import os
import sys

import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from spring_slider.parameters import DEFAULT_PARAMS, DAParams
from spring_slider.dynamics import rhs, make_integrator

from dapper.mods import HiddenMarkovModel, Chronology, GaussRV
import dapper.da_methods as da


def integrate_trajectory(params, x0, t0, t1, dt_save):
    import diffrax
    term = diffrax.ODETerm(lambda t, x, args: rhs(x, t, params))
    solver = diffrax.Tsit5()
    ctrl = diffrax.PIDController(rtol=1e-8, atol=1e-10)
    t_save = jnp.arange(t0, t1 + dt_save * 0.5, dt_save)
    sol = diffrax.diffeqsolve(
        term, solver, t0=t0, t1=t1, dt0=0.01,
        y0=jnp.array(x0),
        stepsize_controller=ctrl,
        saveat=diffrax.SaveAt(ts=t_save),
        max_steps=int((t1 - t0) / dt_save * 200),
    )
    return np.array(sol.ts), np.array(sol.ys)


def make_dyn_step(params, dt_obs, n_substeps=None):
    if n_substeps is None:
        n_substeps = max(1, int(round(dt_obs)))
    integrate = make_integrator(params)
    from jax import vmap, jit

    @jit
    def _propagate(E_jax, t0, t1):
        return vmap(lambda x0: integrate(x0, t0, t1))(E_jax)

    def dyn_model(E, t, dt):
        dt_sub = dt / n_substeps
        E_jax = jnp.array(E)
        t_cur = float(t)
        for _ in range(n_substeps):
            E_jax = _propagate(E_jax, t_cur, t_cur + dt_sub)
            t_cur += dt_sub
        return np.asarray(E_jax)

    return dyn_model


def run_interval_experiment(params, da_p, dt_obs, n_obs, x_bg, t_bg, rng_seed):
    DT_SAVE = 0.1
    stride = max(1, int(round(dt_obs / DT_SAVE)))
    start_idx = 200
    obs_indices = start_idx + stride * np.arange(n_obs + 1)
    obs_indices = np.clip(obs_indices, 0, len(t_bg) - 1)

    x_true = x_bg[obs_indices]  # (n_obs+1, 3)
    y_obs = x_true[1:, 0] + da_p.sigma_obs * np.random.RandomState(rng_seed).randn(n_obs)

    dyn_model = make_dyn_step(params, dt_obs)
    burnin = max(0.0, dt_obs * 2)
    tseq = Chronology(dt=float(dt_obs), dko=1, T=n_obs * float(dt_obs), BurnIn=burnin)

    HMM = HiddenMarkovModel(
        Dyn=dict(M=3, model=dyn_model, noise=GaussRV(C=0)),
        Obs=dict(
            M=1,
            model=lambda E: E[:, :1],
            noise=GaussRV(C=np.array([[da_p.sigma_obs**2]])),
        ),
        tseq=tseq,
        X0=GaussRV(mu=x_true[0], C=np.eye(3) * da_p.sigma_prior_det**2),
    )

    xx = x_true
    yy = y_obs.reshape(-1, 1)

    try:
        xp = da.iEnKS("Sqrt", N=da_p.n_ensemble, Lag=1,
                      nIter=da_p.n_iter_ienkf, infl=da_p.inflation_det)
        xp.assimilate(HMM, xx, yy)
        mu_a = np.array(xp.stats.mu.a)
        if mu_a.shape[0] == n_obs + 1:
            mu_a = mu_a[1:]
        spinup = int(n_obs * 0.20)
        rmse = float(np.sqrt(np.mean((mu_a[spinup:, 0] - x_true[1:][spinup:, 0]) ** 2)))
    except Exception as e:
        print(f"    [warn] dt_obs={dt_obs}: assimilation failed: {e}")
        rmse = np.nan

    return rmse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    if args.output_dir is None:
        out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    else:
        out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    da_p = DAParams()
    params = DEFAULT_PARAMS
    N_OBS = da_p.n_obs_is
    u0 = [0.05, 0.0, 0.0]
    DT_SAVE = 0.1

    max_dt = max(da_p.dt_obs_values)
    T_bg = 400.0 + (N_OBS + 10) * max_dt + 100.0
    print("Integrating background trajectory...")
    t_bg, x_bg = integrate_trajectory(params, u0, 0.0, T_bg, DT_SAVE)

    warmup_idx = np.searchsorted(t_bg, 400.0)
    t_bg = t_bg[warmup_idx:]
    x_bg = x_bg[warmup_idx:]

    dt_obs_vals = list(da_p.dt_obs_values)
    rmse_vals = []

    for i, dt_obs in enumerate(dt_obs_vals):
        print(f"  dt_obs={dt_obs} ({i + 1}/{len(dt_obs_vals)})...")
        rmse = run_interval_experiment(
            params, da_p, float(dt_obs), N_OBS, x_bg, t_bg,
            rng_seed=da_p.rng_seed_bayes_det + int(dt_obs),
        )
        rmse_vals.append(rmse)
        print(f"    RMSE x1 = {rmse:.4f}")

    np.savez(
        os.path.join(out_dir, "enkf_interval_sensitivity.npz"),
        dt_obs_vals=np.array(dt_obs_vals, dtype=float),
        rmse_vals=np.array(rmse_vals),
        N_OBS=N_OBS,
    )
    print(f"Saved {os.path.join(out_dir, 'enkf_interval_sensitivity.npz')}")


if __name__ == "__main__":
    main()
