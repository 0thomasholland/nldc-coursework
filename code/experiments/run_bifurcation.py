"""
Bifurcation diagram: sweep kappa_prime from 0.20 to 1.10 and collect
local maxima of x1 for each value.
"""

import argparse
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import diffrax
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from spring_slider.parameters import Params, DAParams, compute_kappa
from spring_slider.dynamics import rhs


def _integrate_single(kp_beta1_beta2_rho_v0_nu):
    kp, beta1, beta2, rho, v0, nu = kp_beta1_beta2_rho_v0_nu
    kappa = compute_kappa(beta1, beta2, rho, kp)

    import dataclasses
    from spring_slider.parameters import Params
    p = Params(
        beta1=beta1, beta2=beta2, rho=rho, kappa_prime=kp,
        v0=v0, nu=nu
    )

    term = diffrax.ODETerm(lambda t, x, args: rhs(x, t, p))
    solver = diffrax.Tsit5()
    ctrl = diffrax.PIDController(rtol=1e-8, atol=1e-8)
    dt_save = 0.05
    T_total = 3000.0
    T_transient = 1000.0
    t_save = jnp.arange(T_transient, T_total + dt_save * 0.5, dt_save)
    sol = diffrax.diffeqsolve(
        term, solver, t0=0.0, t1=T_total, dt0=0.01,
        y0=jnp.array([0.05, 0.0, 0.0]),
        stepsize_controller=ctrl,
        saveat=diffrax.SaveAt(ts=t_save),
        max_steps=int(T_total / dt_save * 200),
    )
    x1 = np.array(sol.ys[:, 0])
    maxima = []
    for i in range(1, len(x1) - 1):
        if x1[i] > x1[i - 1] and x1[i] >= x1[i + 1]:
            maxima.append(x1[i])
    return maxima


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--n-workers", type=int, default=None)
    args = parser.parse_args()

    da_p = DAParams()
    base_params = Params()

    kappa_prime_vals = np.linspace(da_p.kappa_lo, da_p.kappa_hi, da_p.n_kappa)
    print(f"kappa_prime sweep: {da_p.kappa_lo} -> {da_p.kappa_hi}, N={da_p.n_kappa}")

    # build argument tuples (avoiding JAX tracing overhead in subprocesses)
    arg_list = [
        (float(kp), base_params.beta1, base_params.beta2, base_params.rho,
         base_params.v0, base_params.nu)
        for kp in kappa_prime_vals
    ]

    maxima_by_kappa = [None] * da_p.n_kappa

    # integrate sequentially (JAX handles CPU parallelism internally);
    # use ProcessPoolExecutor for coarse-grained parallelism if n_workers > 1
    n_workers = args.n_workers or 1
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = {pool.submit(_integrate_single, a): i for i, a in enumerate(arg_list)}
            for i_done, fut in enumerate(as_completed(futures)):
                idx = futures[fut]
                maxima_by_kappa[idx] = fut.result()
                if (i_done + 1) % 100 == 0:
                    print(f"  {i_done + 1}/{da_p.n_kappa}")
    else:
        for i, args_i in enumerate(arg_list):
            maxima_by_kappa[i] = _integrate_single(args_i)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{da_p.n_kappa}")

    n_with_maxima = sum(1 for m in maxima_by_kappa if m)
    print(f"kappa values with >= 1 maximum: {n_with_maxima}")

    # flatten to arrays: kp_flat[i] and max_flat[i] are paired
    kp_flat = []
    max_flat = []
    for kp, maxima in zip(kappa_prime_vals, maxima_by_kappa):
        if maxima:
            for m in maxima:
                kp_flat.append(kp)
                max_flat.append(m)

    if args.output_dir is None:
        out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    else:
        out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    np.savez(
        os.path.join(out_dir, "bifurcation.npz"),
        kappa_prime_vals=kappa_prime_vals,
        kp_flat=np.array(kp_flat),
        max_flat=np.array(max_flat),
    )
    print(f"Saved {os.path.join(out_dir, 'bifurcation.npz')}")


if __name__ == "__main__":
    main()
