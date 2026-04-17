"""
SDE ensemble analysis: divergence of trajectories and push-forward distributions.
"""

import argparse
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from spring_slider.parameters import DEFAULT_PARAMS, DAParams
from spring_slider.dynamics import make_integrator, make_sde_ensemble_integrator


def get_attractor_point(params, u0, T_warmup=400.0, dt_save=0.1):
    from spring_slider.dynamics import rhs
    import diffrax

    term = diffrax.ODETerm(lambda t, x, args: rhs(x, t, params))
    solver = diffrax.Tsit5()
    controller = diffrax.PIDController(rtol=1e-8, atol=1e-10)
    sol = diffrax.diffeqsolve(
        term, solver, t0=0.0, t1=T_warmup, dt0=0.01,
        y0=jnp.array(u0),
        stepsize_controller=controller,
        saveat=diffrax.SaveAt(t1=True),
        max_steps=100000,
    )
    return np.array(sol.ys[0])


def integrate_sde_trajectory(params, noise_case, sigma, x0, t0, t1, key, dt_inner=0.001):
    from spring_slider.dynamics import make_sde_integrator
    integrate_sde = make_sde_integrator(params, noise_case, sigma, dt_inner)
    return np.array(integrate_sde(jnp.array(x0), t0, t1, key))


def find_events(x1_series, threshold=2.0):
    crossings = []
    for i in range(1, len(x1_series)):
        if x1_series[i - 1] < threshold <= x1_series[i]:
            crossings.append(i)
    return crossings


def compute_interevent_intervals(x1_series, dt_save, threshold=2.0):
    events = find_events(x1_series, threshold)
    if len(events) < 2:
        return np.array([])
    times = np.array(events) * dt_save
    return np.diff(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    da = DAParams()
    params = DEFAULT_PARAMS
    u0 = [0.05, 0.0, 0.0]
    DT_SAVE = 0.1
    PUSH_SNAPSHOTS = list(da.push_snapshot_offsets)
    X1_THRESH = 2.0

    if args.output_dir is None:
        out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    else:
        out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    # warm up on the attractor
    print("Warming up to attractor...")
    x_attractor = get_attractor_point(params, u0, T_warmup=da.t_sde_start)

    results = {}

    for noise_case, case_name in [(1, "x1"), (2, "x23")]:
        for sigma in da.sigma_vals:
            print(f"  SDE case={case_name}, sigma={sigma}")
            key = jax.random.PRNGKey(10000 + int(sigma * 1e6) + noise_case * 100)

            # 1. Ensemble spread: N members from t_sde_start to t_sde_end
            E0 = np.tile(x_attractor, (da.n_sde_ensemble, 1)).astype(np.float32)
            # small perturbations
            key, subkey = jax.random.split(key)
            E0 = E0 + np.array(jax.random.normal(subkey, (da.n_sde_ensemble, 3))) * 1e-4

            propagate = make_sde_ensemble_integrator(
                params, noise_case, sigma, dt_inner=da.sde_dt
            )
            key, subkey = jax.random.split(key)
            E_end = np.array(
                propagate(jnp.array(E0), da.t_sde_start, da.t_sde_end, subkey)
            )

            spread_x1 = float(np.std(E_end[:, 0]))
            spread_x2 = float(np.std(E_end[:, 1]))
            spread_x3 = float(np.std(E_end[:, 2]))

            # 2. Divergence trajectories: track spread over time
            n_div = 50  # smaller ensemble for divergence tracking
            key, subkey = jax.random.split(key)
            E_div0 = np.tile(x_attractor, (n_div, 1)).astype(np.float64)
            E_div0 = E_div0 + np.array(
                jax.random.normal(subkey, (n_div, 3)) * 1e-5
            )

            t_div = np.arange(da.t_sde_start, da.t_sde_end + DT_SAVE * 0.5, DT_SAVE)
            spread_history = np.zeros(len(t_div))

            from spring_slider.dynamics import make_sde_integrator
            integrate_sde = make_sde_integrator(params, noise_case, sigma, dt_inner=da.sde_dt)

            E_cur = jnp.array(E_div0)
            t_cur = da.t_sde_start
            spread_history[0] = float(jnp.std(E_cur[:, 0]))

            for step_i, t_next in enumerate(t_div[1:], 1):
                key, subkey = jax.random.split(key)
                keys = jax.random.split(subkey, n_div)
                from jax import vmap, jit
                E_cur = jit(vmap(lambda x0, k: integrate_sde(x0, t_cur, t_next, k)))(
                    E_cur, keys
                )
                spread_history[step_i] = float(jnp.std(E_cur[:, 0]))
                t_cur = float(t_next)

            # 3. Push-forward clouds at snapshot times
            clouds = {}
            for snap_offset in PUSH_SNAPSHOTS:
                snap_t = da.t_sde_start + snap_offset
                key, subkey = jax.random.split(key)
                keys_snap = jax.random.split(subkey, 200)
                E_snap0 = np.tile(x_attractor, (200, 1)).astype(np.float64)
                key, subkey = jax.random.split(key)
                E_snap0 += np.array(jax.random.normal(subkey, (200, 3))) * 1e-3
                from jax import vmap, jit
                E_snap = np.array(
                    jit(vmap(lambda x0, k: integrate_sde(
                        x0, da.t_sde_start, snap_t, k
                    )))(jnp.array(E_snap0), keys_snap)
                )
                clouds[snap_offset] = E_snap

            # 4. Inter-event intervals via a single long SDE trajectory
            key, subkey = jax.random.split(key)
            from spring_slider.dynamics import make_sde_integrator
            integrate_sde_long = make_sde_integrator(
                params, noise_case, sigma, dt_inner=da.sde_dt
            )
            # integrate in chunks and record x1 densely
            T_long = 2000.0
            chunk = 100.0
            n_chunks = int(T_long / chunk)
            x1_dense = []
            x_cur = jnp.array(x_attractor)
            t_cur = da.t_sde_start
            for _ in range(n_chunks):
                key, subkey = jax.random.split(key)
                x_next = integrate_sde_long(x_cur, t_cur, t_cur + chunk, subkey)
                x1_dense.append(float(x_next[0]))
                x_cur = x_next
                t_cur += chunk

            iei = compute_interevent_intervals(np.array(x1_dense), chunk, X1_THRESH)

            key_str = f"case{case_name}_sigma{sigma:.4f}"
            results[key_str] = {
                "E_end": E_end,
                "spread_x1": spread_x1,
                "spread_x2": spread_x2,
                "spread_x3": spread_x3,
                "t_div": t_div,
                "spread_history": spread_history,
                "clouds": clouds,
                "interevent_intervals": iei,
            }
            print(
                f"    spread x1={spread_x1:.4f}, IEI count={len(iei)}"
            )

    # flatten results for npz
    save_dict = {}
    for k, v in results.items():
        save_dict[f"{k}_E_end"] = v["E_end"]
        save_dict[f"{k}_spread_x1"] = v["spread_x1"]
        save_dict[f"{k}_spread_history"] = v["spread_history"]
        save_dict[f"{k}_t_div"] = v["t_div"]
        save_dict[f"{k}_iei"] = v["interevent_intervals"]
        for snap_t, cloud in v["clouds"].items():
            save_dict[f"{k}_cloud_{snap_t:.0f}"] = cloud

    # store metadata
    save_dict["sigma_vals"] = np.array(da.sigma_vals)
    save_dict["push_snapshots"] = np.array(da.push_snapshot_offsets)
    save_dict["t_sde_start"] = da.t_sde_start
    save_dict["t_sde_end"] = da.t_sde_end

    np.savez(os.path.join(out_dir, "sde_ensembles.npz"), **save_dict)
    print(f"Saved {os.path.join(out_dir, 'sde_ensembles.npz')}")


if __name__ == "__main__":
    main()
