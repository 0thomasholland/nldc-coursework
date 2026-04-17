import dataclasses
from math import sqrt


def compute_kappa(beta1, beta2, rho, kappa_prime):
    kappa_cr1 = beta1 - 1.0
    num = (
        kappa_cr1
        + rho * (2.0 * beta1 + (beta2 - 1.0) * (2.0 + rho))
        + sqrt(4.0 * rho**2 * (kappa_cr1 + beta2) + (kappa_cr1 + rho**2 * (beta2 - 1.0)) ** 2)
    )
    kappa_cr2 = num / (2.0 * (1.0 + rho))
    return kappa_prime * kappa_cr2


@dataclasses.dataclass
class Params:
    beta1: float = 1.0
    beta2: float = 0.84
    rho: float = 0.048
    kappa_prime: float = 0.8544
    v0: float = 1.0
    nu: float = 0.001  # radiation damping

    # kappa is derived; not set directly (≈ 0.0686 for default params)
    kappa: float = dataclasses.field(init=False)

    def __post_init__(self):
        self.kappa = compute_kappa(self.beta1, self.beta2, self.rho, self.kappa_prime)


@dataclasses.dataclass
class DAParams:
    # Observation noise
    sigma_obs: float = 0.05

    # Ensemble sizes
    n_ensemble: int = 400

    # Observation interval
    dt_obs: float = 4.0

    # Prior widths
    sigma_prior_det: float = 0.2
    sigma_prior_sde: float = 0.1

    # Multiplicative inflation
    inflation_det: float = 1.05
    inflation_sde: float = 1.3

    # Integration time
    t_total: float = 4000.0
    t_warmup: float = 400.0
    dt_save: float = 0.1

    # Observation window
    n_obs_bayes: int = 50
    spinup_frac: float = 0.20

    # SDE noise
    sigma_sde: float = 0.01
    sigma_sde_x23: float = 0.01

    # IEnKS settings
    n_iter_ienkf: int = 6

    # Observation intervals sensitivity experiment
    dt_obs_values: tuple = (1, 2, 4, 8, 16, 32, 64)
    n_obs_is: int = 20

    # Event forecasting
    n_events: int = 15
    n_forecast: int = 5
    t_event_window: float = 25.0
    x1_slip_threshold: float = 2.0

    # Bifurcation sweep
    n_kappa: int = 1000
    kappa_lo: float = 0.20
    kappa_hi: float = 1.10

    # SDE ensemble analysis
    n_sde_ensemble: int = 200
    t_sde_start: float = 400.0
    t_sde_end: float = 800.0
    sigma_vals: tuple = (0.005, 0.01, 0.02)
    sde_dt: float = 0.001
    push_snapshot_offsets: tuple = (1.0, 20.0, 40.0, 60.0, 90.0)

    # Predictability
    sigma_init_pred: float = 0.05
    dt_step_pred: float = 5.0

    # Seeds
    rng_seed_bayes_det: int = 42
    rng_seed_bayes_sde: int = 123
    rng_seed_bayes_sde_x23: int = 67
    rng_seed_event_fc: int = 123
    rng_seed_event_obs: int = 42


DEFAULT_PARAMS = Params()
DEFAULT_DA_PARAMS = DAParams()
