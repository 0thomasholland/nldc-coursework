"""
Event-based forecasting: assimilate observations around slip events,
then forecast future event timing.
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


def find_events(x1_series, times, threshold=2.0):
    event_times = []
    for i in range(1, len(x1_series)):
        if x1_series[i - 1] < threshold <= x1_series[i]:
            event_times.append(times[i])
    return event_times


def make_dyn_step(params, n_substeps=5):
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
    T_LONG = 8000.0
    DT_SAVE = 0.1
    u0 = [0.05, 0.0, 0.0]
    X1_THRESH = da_p.x1_slip_threshold
    N_EVENTS = da_p.n_events
    N_FORECAST = da_p.n_forecast
    T_WINDOW = da_p.t_event_window
    DT_OBS_BURST = 2.0
    N_OBS_PER_EVENT = 5
    N_ENS = 200
    N_ITER = da_p.n_iter_ienkf
    INFL = da_p.inflation_det
    SIGMA_OBS = da_p.sigma_obs
    R_val = SIGMA_OBS**2

    print("Integrating long truth trajectory...")
    t_truth, x_truth = integrate_trajectory(params, u0, 0.0, T_LONG, DT_SAVE)
    warmup_mask = t_truth >= 400.0
    t_truth = t_truth[warmup_mask]
    x_truth = x_truth[warmup_mask]

    event_times = find_events(x_truth[:, 0], t_truth, X1_THRESH)
    print(f"Found {len(event_times)} events")

    if len(event_times) < N_EVENTS + N_FORECAST:
        print("Not enough events — extend T_LONG")
        return

    assim_events = event_times[:N_EVENTS]
    forecast_events = event_times[N_EVENTS: N_EVENTS + N_FORECAST]

    rng_obs = np.random.RandomState(da_p.rng_seed_event_obs)
    all_t_obs = []
    all_y_obs = []
    all_x_true_obs = []

    for ev_t in assim_events:
        for k in range(N_OBS_PER_EVENT):
            t_ob = ev_t + k * DT_OBS_BURST
            idx = np.argmin(np.abs(t_truth - t_ob))
            x_true_k = x_truth[idx]
            y_ob = x_true_k[0] + SIGMA_OBS * rng_obs.randn()
            all_t_obs.append(t_ob)
            all_y_obs.append(y_ob)
            all_x_true_obs.append(x_true_k)

    all_t_obs = np.array(all_t_obs)
    all_y_obs = np.array(all_y_obs)
    all_x_true_obs = np.stack(all_x_true_obs)

    n_total_obs = len(all_t_obs)
    t_start_assim = all_t_obs[0] - DT_OBS_BURST
    idx0 = np.argmin(np.abs(t_truth - t_start_assim))
    x0_assim = x_truth[idx0]

    xx = np.vstack([x0_assim[None], all_x_true_obs])  # (n+1, 3)
    yy = all_y_obs.reshape(-1, 1)

    dyn_model = make_dyn_step(params, n_substeps=5)
    tseq = Chronology(dt=DT_OBS_BURST, dko=1, T=n_total_obs * DT_OBS_BURST, BurnIn=0.0)

    HMM = HiddenMarkovModel(
        Dyn=dict(M=3, model=dyn_model, noise=GaussRV(C=0)),
        Obs=dict(M=1, model=lambda E: E[:, :1], noise=GaussRV(C=np.array([[R_val]]))),
        tseq=tseq,
        X0=GaussRV(mu=x0_assim, C=np.eye(3) * da_p.sigma_prior_det**2),
    )

    xp = da.iEnKS("Sqrt", N=N_ENS, Lag=1, nIter=N_ITER, infl=INFL)
    xp.assimilate(HMM, xx, yy)

    mu_a = np.array(xp.stats.mu.a)
    if mu_a.shape[0] == n_total_obs + 1:
        post_mean = mu_a[-1]
        post_std = np.array(xp.stats.spread.a)[-1]
    else:
        post_mean = mu_a[-1]
        post_std = np.array(xp.stats.spread.a)[-1]

    # forecast from posterior
    rng_fc = np.random.RandomState(da_p.rng_seed_event_fc)
    E_post = post_mean + post_std * rng_fc.randn(N_ENS, 3)

    integrate = make_integrator(params)
    from jax import vmap, jit

    @jit
    def _prop(E_jax, t0, t1):
        return vmap(lambda x0: integrate(x0, t0, t1))(E_jax)

    t_assim_end = float(all_t_obs[-1])
    t_forecast_end = t_assim_end + T_WINDOW
    dt_fc = 0.5
    n_fc_steps = int(round(T_WINDOW / dt_fc))

    E_jax = jnp.array(E_post)
    event_detected = np.zeros(N_ENS, dtype=bool)
    t_fc = t_assim_end

    for _ in range(n_fc_steps):
        x1_before = np.array(E_jax[:, 0])
        E_jax = _prop(E_jax, t_fc, t_fc + dt_fc)
        x1_after = np.array(E_jax[:, 0])
        crossed = (x1_before < X1_THRESH) & (x1_after >= X1_THRESH)
        event_detected |= crossed
        t_fc += dt_fc

    p_event = float(np.mean(event_detected))
    actual_in_window = [t for t in forecast_events if t_assim_end <= t <= t_forecast_end]
    print(f"P(event in window {T_WINDOW:.1f}) = {p_event:.3f}")
    print(f"Actual events in window: {len(actual_in_window)}")

    np.savez(
        os.path.join(out_dir, "enkf_event_forecast.npz"),
        t_assim_end=t_assim_end,
        t_forecast_end=t_forecast_end,
        p_event_in_window=p_event,
        T_window=T_WINDOW,
        event_detected=event_detected,
        actual_forecast_events=np.array(forecast_events),
        actual_in_window=np.array(actual_in_window),
        post_mean=post_mean,
        post_std=post_std,
        assim_event_times=np.array(assim_events),
        all_t_obs=all_t_obs,
        all_y_obs=all_y_obs,
    )
    print(f"Saved {os.path.join(out_dir, 'enkf_event_forecast.npz')}")


if __name__ == "__main__":
    main()
