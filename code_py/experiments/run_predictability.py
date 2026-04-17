"""
Ensemble-based predictability analysis: entropy growth and predictability horizon T*.
"""

import argparse
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from spring_slider.parameters import DEFAULT_PARAMS, DAParams
from spring_slider.dynamics import make_ensemble_integrator


def gaussian_entropy_3d(cov_matrix):
    sign, logdet = np.linalg.slogdet(cov_matrix)
    if sign <= 0:
        logdet = -30.0
    return 1.5 * (1.0 + np.log(2.0 * np.pi)) + 0.5 * logdet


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

    det_path = os.path.join(out_dir, "deterministic.npz")
    if os.path.exists(det_path):
        det_data = np.load(det_path)
        x_det = det_data["x"]  # (N, 3)
        lambdas = det_data["lambdas"]
        D_KY = float(det_data["D_KY"])
    else:
        print("deterministic.npz not found — integrating from scratch...")
        from experiments.run_deterministic import integrate_trajectory
        t_all, x_all = integrate_trajectory(params, [0.05, 0.0, 0.0], 4000.0, 0.1)
        warmup_idx = np.searchsorted(t_all, 400.0)
        x_det = x_all[warmup_idx:]
        lambdas = np.array([0.05, 0.0, -0.05])  # placeholder
        D_KY = 2.0

    lambda1 = float(lambdas[0])
    tau_L = 1.0 / lambda1
    print(f"lambda1 = {lambda1:.6f},  tau_L = {tau_L:.1f}")

    # attractor covariance → climate entropy
    cov_inf = np.cov(x_det.T)  # (3, 3)
    H_climate = gaussian_entropy_3d(cov_inf)
    print(f"H_climate = {H_climate:.4f} nats")

    # initial distribution: narrow Gaussian at a point ~25% into attractor
    mu_init_idx = int(0.25 * len(x_det))
    mu_init = x_det[mu_init_idx]
    sigma_init = da_p.sigma_init_pred
    H0 = 1.5 * (1.0 + np.log(2.0 * np.pi * sigma_init**2))
    print(f"H0 = {H0:.4f},  mu_init = {np.round(mu_init, 4)}")

    N_ENS = 500
    rng = np.random.RandomState(42)
    E = mu_init + sigma_init * rng.randn(N_ENS, 3)

    propagate = make_ensemble_integrator(params)

    T_MAX_PRED = 4.0 * tau_L
    DT_STEP = da_p.dt_step_pred
    n_steps = int(round(T_MAX_PRED / DT_STEP))
    print(f"Push-forward: DT={DT_STEP}, T_max={T_MAX_PRED:.1f}, steps={n_steps}, ens={N_ENS}")

    t_vals = [0.0]
    entropy_vals = [H0]
    rmse_spread = [sigma_init]

    t_cur = 0.0
    E_jax = jnp.array(E)
    for step in range(n_steps):
        E_jax = propagate(E_jax, t_cur, t_cur + DT_STEP)
        E_np = np.array(E_jax)
        cov_t = np.cov(E_np.T)
        H_t = gaussian_entropy_3d(cov_t)
        spread_t = float(np.std(E_np[:, 0]))
        t_cur += DT_STEP
        t_vals.append(t_cur)
        entropy_vals.append(H_t)
        rmse_spread.append(spread_t)
        if step % 5 == 0:
            print(f"  step {step + 1}/{n_steps}, t={t_cur:.1f}, H={H_t:.4f}")

    t_vals = np.array(t_vals)
    entropy_vals = np.array(entropy_vals)
    rmse_spread = np.array(rmse_spread)

    # predictability horizon T*: time when H crosses H0 + (1-1/e)(H_climate - H0)
    H_threshold = H0 + (1.0 - 1.0 / np.e) * (H_climate - H0)
    T_star_idx = np.argmax(entropy_vals >= H_threshold)
    T_star = float(t_vals[T_star_idx]) if T_star_idx > 0 else np.nan

    print(f"T* = {T_star:.1f},  tau_L = {tau_L:.1f}")

    # early-time entropy growth rate (compare to lambda1)
    n_fit = max(2, int(0.2 * n_steps))
    if n_fit < len(t_vals) and t_vals[n_fit] > 0:
        dH_dt_early = (entropy_vals[n_fit] - entropy_vals[0]) / t_vals[n_fit]
    else:
        dH_dt_early = np.nan
    print(f"Measured dH/dt (early) = {dH_dt_early:.6f}  vs  lambda1 = {lambda1:.6f}")

    np.savez(
        os.path.join(out_dir, "predictability.npz"),
        t_vals=t_vals,
        entropy_vals=entropy_vals,
        rmse_spread=rmse_spread,
        lambda1=lambda1,
        tau_L=tau_L,
        H_climate=H_climate,
        H0=H0,
        H_threshold=H_threshold,
        T_star=T_star,
        sigma_init=sigma_init,
        mu_init=mu_init,
        DT_STEP=DT_STEP,
    )
    print(f"Saved {os.path.join(out_dir, 'predictability.npz')}")


if __name__ == "__main__":
    main()
