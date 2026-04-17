import jax
import jax.numpy as jnp
from jax import jit, vmap
import diffrax
import lineax
import numpy as np

from spring_slider.parameters import Params


def rhs(x, t, params):
    x1, x2, x3 = x[0], x[1], x[2]
    ex = jnp.exp(x1)
    D = 1.0 + params.nu * ex
    A = (
        -params.kappa * (ex - params.v0)
        + ex * (x1 * (params.beta1 - 1.0) + x2 - x3)
        + params.rho * ex * (params.beta2 * x1 + x3)
    )
    dx1 = A / D
    dx2 = -params.kappa * (ex - params.v0) - params.nu * ex * dx1
    dx3 = -params.rho * ex * (params.beta2 * x1 + x3)
    return jnp.array([dx1, dx2, dx3])


def make_integrator(params, rtol=1e-8, atol=1e-10):
    term = diffrax.ODETerm(lambda t, x, args: rhs(x, t, params))
    solver = diffrax.Tsit5()
    controller = diffrax.PIDController(rtol=rtol, atol=atol)

    @jit
    def integrate(x0, t0, t1):
        sol = diffrax.diffeqsolve(
            term,
            solver,
            t0=t0,
            t1=t1,
            dt0=0.01,
            y0=x0,
            stepsize_controller=controller,
            saveat=diffrax.SaveAt(t1=True),
        )
        return sol.ys[0]

    return integrate


def make_ensemble_integrator(params, rtol=1e-8, atol=1e-10):
    integrate = make_integrator(params, rtol=rtol, atol=atol)

    @jit
    def propagate_ensemble(E, t0, t1):
        # E has shape (N, 3) — rows are ensemble members
        return vmap(lambda x0: integrate(x0, t0, t1))(E)

    return propagate_ensemble


def make_sde_integrator(params, noise_case, sigma, dt_inner=0.001):
    # drift term
    drift_term = diffrax.ODETerm(lambda t, x, args: rhs(x, t, params))

    if noise_case == 1:
        # additive noise on x1 only
        def diffusion_fn(t, x, args):
            return lineax.DiagonalLinearOperator(jnp.array([sigma, 0.0, 0.0]))
    else:
        # additive noise on x2, x3 only
        def diffusion_fn(t, x, args):
            return lineax.DiagonalLinearOperator(jnp.array([0.0, sigma, sigma]))

    def integrate_sde(x0, t0, t1, key):
        bm = diffrax.VirtualBrownianTree(
            t0=t0, t1=t1, tol=dt_inner * 0.1, shape=(3,), key=key
        )
        diffusion_term = diffrax.ControlTerm(diffusion_fn, bm)
        sde_term = diffrax.MultiTerm(drift_term, diffusion_term)
        sol = diffrax.diffeqsolve(
            sde_term,
            diffrax.Heun(),
            t0=t0,
            t1=t1,
            dt0=dt_inner,
            y0=x0,
            saveat=diffrax.SaveAt(t1=True),
            max_steps=500_000,
        )
        return sol.ys[0]

    return jit(integrate_sde)


def make_sde_ensemble_integrator(params, noise_case, sigma, dt_inner=0.001):
    integrate_sde = make_sde_integrator(params, noise_case, sigma, dt_inner)

    @jit
    def propagate_sde_ensemble(E, t0, t1, key):
        # E has shape (N, 3), key is a single PRNGKey that we split per member
        N = E.shape[0]
        keys = jax.random.split(key, N)
        return vmap(lambda x0, k: integrate_sde(x0, t0, t1, k))(E, keys)

    return propagate_sde_ensemble


def make_dapper_step(params, dt_obs, n_substeps=10):
    dt_sub = dt_obs / n_substeps
    integrate = make_integrator(params)

    @jit
    def _propagate_sub(E_jax, t_cur):
        return vmap(lambda x0: integrate(x0, t_cur, t_cur + dt_sub))(E_jax)

    def step(E, t):
        # DAPPER passes E with shape (N, M), t is the current time
        E_jax = jnp.array(E)
        t_cur = float(t)
        for _ in range(n_substeps):
            E_jax = _propagate_sub(E_jax, t_cur)
            t_cur += dt_sub
        return np.asarray(E_jax)

    return step


def make_sde_dapper_step(params, noise_case, sigma, dt_obs, n_substeps=10, dt_inner=0.001):
    dt_sub = dt_obs / n_substeps
    integrate_sde = make_sde_integrator(params, noise_case, sigma, dt_inner)

    def step(E, t, /, *, key):
        E_jax = jnp.array(E)
        t_cur = float(t)
        for i in range(n_substeps):
            key, subkey = jax.random.split(key)
            N = E_jax.shape[0]
            keys = jax.random.split(subkey, N)
            E_jax = jit(vmap(lambda x0, k: integrate_sde(x0, t_cur, t_cur + dt_sub, k)))(
                E_jax, keys
            )
            t_cur += dt_sub
        return np.asarray(E_jax)

    return step
