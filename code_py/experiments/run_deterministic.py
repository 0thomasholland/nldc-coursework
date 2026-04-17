"""
Integrate the deterministic spring-slider ODE, compute Lyapunov spectrum
and correlation dimension, save results to data/deterministic.npz.
"""

import argparse
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import diffrax

# allow running from repo root or experiments/ directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from spring_slider.parameters import DEFAULT_PARAMS
from spring_slider.dynamics import rhs, make_integrator
from spring_slider.lyapunov import compute_lyapunov, kaplan_yorke_dim
from spring_slider.dimension import correlation_dimension, theiler_window


def integrate_trajectory(params, x0, T_total, dt_save):
    term = diffrax.ODETerm(lambda t, x, args: rhs(x, t, params))
    solver = diffrax.Tsit5()
    controller = diffrax.PIDController(rtol=1e-8, atol=1e-10)
    t_save = jnp.arange(0.0, T_total + dt_save * 0.5, dt_save)
    sol = diffrax.diffeqsolve(
        term,
        solver,
        t0=0.0,
        t1=T_total,
        dt0=0.01,
        y0=jnp.array(x0),
        stepsize_controller=controller,
        saveat=diffrax.SaveAt(ts=t_save),
        max_steps=int(T_total / dt_save * 100),
    )
    return np.array(sol.ts), np.array(sol.ys)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    params = DEFAULT_PARAMS
    print(
        f"Parameters: beta1={params.beta1}, beta2={params.beta2}, rho={params.rho}, "
        f"kappa={params.kappa:.6f}, v0={params.v0}, nu={params.nu}"
    )

    T_TOTAL = 4000.0
    T_WARMUP = 400.0
    DT_SAVE = 0.1
    u0 = [0.05, 0.0, 0.0]

    # 1. Integrate ODE
    print("Integrating ODE...")
    t_all, x_all = integrate_trajectory(params, u0, T_TOTAL, DT_SAVE)

    warmup_idx = np.searchsorted(t_all, T_WARMUP)
    t_det = t_all[warmup_idx:]
    x_det = x_all[warmup_idx:]  # shape (N, 3)
    print(f"Post-transient trajectory: {len(t_det)} steps")

    # 2. Lyapunov spectrum
    print("Computing Lyapunov spectrum...")
    lambdas, D_KY, lambda_history, t_history = compute_lyapunov(
        params=params,
        x0=u0,
        T_total=T_TOTAL,
        T_warmup=T_WARMUP,
        dt_reortho=1.0,
        dt_inner=0.1,
    )
    print(
        f"lambda = {np.round(lambdas, 5)},  sum = {np.sum(lambdas):.6f}"
    )
    print(f"D_KY = {D_KY:.4f},  tau_L = {1.0 / lambdas[0]:.3f}")

    # 3. Correlation dimension
    print("Computing correlation dimension...")
    T_theiler = theiler_window(x_det)
    result_tw = correlation_dimension(x_det, theiler=T_theiler)
    result_no = correlation_dimension(x_det, theiler=0)
    print(
        f"d2 = {result_tw['d2']:.4f} (Theiler={T_theiler}), "
        f"{result_no['d2']:.4f} (no Theiler)"
    )

    # 4. Save
    if args.output_dir is None:
        out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    else:
        out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    sr_tw = result_tw["slope_region"]
    sr_no = result_no["slope_region"]
    # convert slice to array indices for npz storage
    idx_tw = np.arange(*sr_tw.indices(len(result_tw["logeps"])))
    idx_no = np.arange(*sr_no.indices(len(result_no["logeps"])))

    np.savez(
        os.path.join(out_dir, "deterministic.npz"),
        t=t_det,
        x=x_det,
        lambdas=lambdas,
        lambda_history=lambda_history,
        t_history=t_history,
        D_KY=D_KY,
        d2_tw=result_tw["d2"],
        d2_no=result_no["d2"],
        T_theiler=T_theiler,
        logC_tw=result_tw["logC"],
        logeps_tw=result_tw["logeps"],
        logC_no=result_no["logC"],
        logeps_no=result_no["logeps"],
        slope_region_tw=idx_tw,
        slope_region_no=idx_no,
    )
    print(f"Saved {os.path.join(out_dir, 'deterministic.npz')}")


if __name__ == "__main__":
    main()
