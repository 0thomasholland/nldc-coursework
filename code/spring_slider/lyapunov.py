import jax
import jax.numpy as jnp
import jax.lax as lax
import numpy as np

from spring_slider.parameters import Params, DEFAULT_PARAMS
from spring_slider.dynamics import rhs



def _aug_rhs(aug, t, params):
    # aug = [x(3), Q_flat(9)] where Q is 3x3 column-major
    x = aug[:3]
    Q = aug[3:].reshape(3, 3)
    dx = rhs(x, t, params)
    J = jax.jacfwd(rhs, argnums=0)(x, t, params)
    dQ = J @ Q
    return jnp.concatenate([dx, dQ.ravel()])


def kaplan_yorke_dim(lambdas):
    # pure-numpy version — only called with concrete values
    ls = np.sort(np.array(lambdas))[::-1]
    cumsum = np.cumsum(ls)
    j = int(np.sum(cumsum >= 0.0))
    if j == 0:
        return 0.0
    if j >= len(ls):
        return float(len(ls))
    return float(j) + cumsum[j - 1] / abs(ls[j])


def compute_lyapunov(params=None, x0=None, T_total=4000.0, T_warmup=400.0,
                     dt_reortho=1.0, dt_inner=0.1):
    if params is None:
        params = DEFAULT_PARAMS
    if x0 is None:
        x0 = jnp.array([0.05, 0.0, 0.0])
    else:
        x0 = jnp.array(x0)

    n_inner = int(round(dt_reortho / dt_inner))
    dt_inner_actual = dt_reortho / n_inner

    n_reortho_total = int(round(T_total / dt_reortho))
    n_warmup_steps = int(round(T_warmup / dt_reortho))
    n_post_steps = n_reortho_total - n_warmup_steps

    # augmented state: [x(3), Q_flat(9)]
    Q0 = jnp.eye(3)
    aug0 = jnp.concatenate([x0, Q0.ravel()])

    def _aug_rk4_step(aug, t, dt):
        k1 = _aug_rhs(aug, t, params)
        k2 = _aug_rhs(aug + 0.5 * dt * k1, t + 0.5 * dt, params)
        k3 = _aug_rhs(aug + 0.5 * dt * k2, t + 0.5 * dt, params)
        k4 = _aug_rhs(aug + dt * k3, t + dt, params)
        return aug + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def inner_step(aug, _):
        t_dummy = 0.0  # system is autonomous, t not used
        return _aug_rk4_step(aug, t_dummy, dt_inner_actual), None

    def reortho_step(carry, _):
        aug = carry
        aug, _ = lax.scan(inner_step, aug, None, length=n_inner)
        x = aug[:3]
        Q = aug[3:].reshape(3, 3)
        Q_new, R = jnp.linalg.qr(Q)
        log_r_diag = jnp.log(jnp.abs(jnp.diag(R)))
        aug_new = jnp.concatenate([x, Q_new.ravel()])
        return aug_new, log_r_diag

    # Warm-up: run without accumulating
    aug_warmup, _ = lax.scan(reortho_step, aug0, None, length=n_warmup_steps)

    # Post-warmup: accumulate log|R_ii| at each reortho step
    aug_final, log_r_history = lax.scan(reortho_step, aug_warmup, None, length=n_post_steps)

    # log_r_history shape: (n_post_steps, 3)
    # running mean Lyapunov estimates at each step
    cumsum_log_r = jnp.cumsum(log_r_history, axis=0)
    step_indices = jnp.arange(1, n_post_steps + 1, dtype=float)[:, None]
    time_elapsed = step_indices * dt_reortho
    lambdas_history = cumsum_log_r / time_elapsed  # (n_post_steps, 3)

    lambdas = np.array(lambdas_history[-1])  # final estimate
    lambdas_sorted = np.sort(lambdas)[::-1]

    D_KY = kaplan_yorke_dim(lambdas_sorted)

    t_history = np.arange(1, n_post_steps + 1) * dt_reortho + T_warmup
    lambdas_history_np = np.array(lambdas_history)

    return np.array(lambdas_sorted), float(D_KY), lambdas_history_np, t_history
