"""
DAPPER-based iEnKS assimilation for three truth cases:
  1. Deterministic ODE truth
  2. SDE truth (noise on x1)
  3. SDE truth (noise on x2, x3)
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


def integrate_sde_trajectory(params, noise_case, sigma, x0, t0, t1, dt_save, seed):
    from spring_slider.dynamics import make_sde_integrator
    key = jax.random.PRNGKey(seed)
    dt_inner = 0.0005
    integrate_sde = make_sde_integrator(params, noise_case, sigma, dt_inner)
    t_pts = np.arange(t0, t1 + dt_save * 0.5, dt_save)
    xs = [np.array(x0)]
    x_cur = jnp.array(x0)
    for i in range(1, len(t_pts)):
        key, subkey = jax.random.split(key)
        x_next = integrate_sde(x_cur, float(t_pts[i - 1]), float(t_pts[i]), subkey)
        xs.append(np.array(x_next))
        x_cur = x_next
    return t_pts, np.stack(xs)


def make_dyn_step(params, n_substeps=10):
    integrate = make_integrator(params)
    from jax import vmap, jit

    @jit
    def _propagate(E_jax, t0, t1):
        return vmap(lambda x0: integrate(x0, t0, t1))(E_jax)

    def dyn_model(E, t, dt):
        # DAPPER calls with (E, t_prev, dt) where t_prev = t_k-1
        dt_sub = dt / n_substeps
        E_jax = jnp.array(E)
        t_cur = float(t)
        for _ in range(n_substeps):
            E_jax = _propagate(E_jax, t_cur, t_cur + dt_sub)
            t_cur += dt_sub
        return np.asarray(E_jax)

    return dyn_model


def obs_model(E):
    # observe x1 only
    return E[:, :1]


def run_case(
    case_name, params, x_true_full, t_obs_abs, y_obs, x0_mean, sigma_prior,
    R_val, n_ensemble, dt_obs, n_obs, burnin, inflation,
    n_iter, output_path, n_substeps=10
):
    print(f"\n  Running case: {case_name}")

    dyn_model = make_dyn_step(params, n_substeps)
    tseq = Chronology(dt=dt_obs, dko=1, T=n_obs * dt_obs, BurnIn=burnin)

    HMM = HiddenMarkovModel(
        Dyn=dict(M=3, model=dyn_model, noise=GaussRV(C=0)),
        Obs=dict(M=1, model=lambda E: obs_model(E), noise=GaussRV(C=np.array([[R_val]]))),
        tseq=tseq,
        X0=GaussRV(mu=x0_mean, C=np.eye(3) * sigma_prior**2),
    )

    # DAPPER expects xx shape (Ko+1, M) and yy shape (Ko, p)
    # x_true_full: (n_obs+1, 3) with row 0 = initial state
    xx = x_true_full  # (n_obs+1, 3)
    yy = y_obs.reshape(-1, 1)  # (n_obs, 1)

    xp = da.iEnKS("Sqrt", N=n_ensemble, Lag=1, nIter=n_iter, infl=inflation)
    xp.assimilate(HMM, xx, yy)

    stats = xp.stats
    mu_a = np.array(stats.mu.a)      # analysis mean, shape (Ko+1, M) or (Ko, M)
    spread_a = np.array(stats.spread.a)  # analysis spread

    # strip off initial step if present
    if mu_a.shape[0] == n_obs + 1:
        mu_a = mu_a[1:]
        spread_a = spread_a[1:]

    spinup = int(n_obs * 0.20)
    keep = slice(spinup, None)

    np.savez(
        output_path,
        t_obs=t_obs_abs[keep],
        y_obs=y_obs[keep],
        x_true_obs=x_true_full[1:][keep],
        post_mean=mu_a[keep],
        post_spread=spread_a[keep],
        n_spinup=spinup,
    )
    rmse = float(np.sqrt(np.mean((mu_a[keep, 0] - x_true_full[1:][keep, 0]) ** 2)))
    print(f"    RMSE x1 = {rmse:.4f}")
    print(f"    Saved {output_path}")
    return rmse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--det-only", action="store_true")
    args = parser.parse_args()

    if args.output_dir is None:
        out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    else:
        out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    da_p = DAParams()
    params = DEFAULT_PARAMS
    DT_SAVE = 0.1
    DT_OBS = da_p.dt_obs
    N_OBS = da_p.n_obs_bayes
    N_SUBSTEPS = 10
    T_TOTAL = 4000.0
    T_WARMUP = 400.0
    u0 = [0.05, 0.0, 0.0]

    print("Integrating background deterministic trajectory...")
    t_bg, x_bg = integrate_trajectory(params, u0, 0.0, T_TOTAL, DT_SAVE)

    # post-warmup segment
    warmup_idx = np.searchsorted(t_bg, T_WARMUP)
    t_pw = t_bg[warmup_idx:]
    x_pw = x_bg[warmup_idx:]

    # anchor window near first slip event
    slip_idx = np.argmax(x_pw[:, 0] >= 2.0)
    stride = max(1, int(round(DT_OBS / DT_SAVE)))
    t_start_idx = max(0, slip_idx - 3 * stride)
    obs_indices = t_start_idx + stride * np.arange(N_OBS + 1)
    obs_indices = np.clip(obs_indices, 0, len(t_pw) - 1)

    t_obs_abs = t_pw[obs_indices[1:]]
    t_start = t_pw[obs_indices[0]]
    x_true_det = x_pw[obs_indices]  # (N_OBS+1, 3)

    rng_det = np.random.RandomState(da_p.rng_seed_bayes_det)
    y_obs_det = x_true_det[1:, 0] + da_p.sigma_obs * rng_det.randn(N_OBS)

    spinup = int(N_OBS * da_p.spinup_frac)
    burnin = spinup * DT_OBS

    print(f"  Observation window: t in [{t_start:.1f}, {t_obs_abs[-1]:.1f}]")
    print(f"  N_ensemble={da_p.n_ensemble}, n_iter={da_p.n_iter_ienkf}")

    run_case(
        "deterministic", params, x_true_det, t_obs_abs, y_obs_det,
        x_true_det[0], da_p.sigma_prior_det,
        da_p.sigma_obs**2, da_p.n_ensemble, DT_OBS, N_OBS, burnin,
        da_p.inflation_det, da_p.n_iter_ienkf,
        os.path.join(out_dir, "enkf_det.npz"), N_SUBSTEPS,
    )

    if args.det_only:
        return

    # SDE truth: noise on x1
    print("\nIntegrating SDE truth (x1 noise)...")
    t_end_sde = t_start + (N_OBS + 1) * DT_OBS + 1.0
    _, x_sde = integrate_sde_trajectory(
        params, 1, da_p.sigma_sde, x_true_det[0],
        t_start, t_end_sde, DT_OBS / 10.0,
        seed=da_p.rng_seed_bayes_sde,
    )
    x_sde_at_obs = np.zeros((N_OBS + 1, 3))
    x_sde_at_obs[0] = x_true_det[0]
    t_sde_pts = np.arange(t_start, t_end_sde + DT_OBS / 10.0 * 0.5, DT_OBS / 10.0)
    for i, t_n in enumerate(t_obs_abs):
        idx = np.argmin(np.abs(t_sde_pts[:len(x_sde)] - t_n))
        x_sde_at_obs[i + 1] = x_sde[min(idx, len(x_sde) - 1)]

    rng_sde = np.random.RandomState(da_p.rng_seed_bayes_sde)
    y_obs_sde = x_sde_at_obs[1:, 0] + da_p.sigma_obs * rng_sde.randn(N_OBS)

    run_case(
        "sde_x1", params, x_sde_at_obs, t_obs_abs, y_obs_sde,
        x_true_det[0], da_p.sigma_prior_sde,
        da_p.sigma_obs**2, da_p.n_ensemble, DT_OBS, N_OBS, burnin,
        da_p.inflation_sde, da_p.n_iter_ienkf,
        os.path.join(out_dir, "enkf_sde.npz"), N_SUBSTEPS,
    )

    # SDE truth: noise on x2, x3
    print("\nIntegrating SDE truth (x2/x3 noise)...")
    _, x_sde_x23 = integrate_sde_trajectory(
        params, 2, da_p.sigma_sde_x23, x_true_det[0],
        t_start, t_end_sde, DT_OBS / 10.0,
        seed=da_p.rng_seed_bayes_sde_x23,
    )
    x_sde_x23_at_obs = np.zeros((N_OBS + 1, 3))
    x_sde_x23_at_obs[0] = x_true_det[0]
    for i, t_n in enumerate(t_obs_abs):
        idx = np.argmin(np.abs(t_sde_pts[:len(x_sde_x23)] - t_n))
        x_sde_x23_at_obs[i + 1] = x_sde_x23[min(idx, len(x_sde_x23) - 1)]

    rng_x23 = np.random.RandomState(da_p.rng_seed_bayes_sde_x23)
    y_obs_x23 = x_sde_x23_at_obs[1:, 0] + da_p.sigma_obs * rng_x23.randn(N_OBS)

    run_case(
        "sde_x23", params, x_sde_x23_at_obs, t_obs_abs, y_obs_x23,
        x_true_det[0], da_p.sigma_prior_sde,
        da_p.sigma_obs**2, da_p.n_ensemble, DT_OBS, N_OBS, burnin,
        da_p.inflation_sde, da_p.n_iter_ienkf,
        os.path.join(out_dir, "enkf_sde_x23.npz"), N_SUBSTEPS,
    )


if __name__ == "__main__":
    main()
