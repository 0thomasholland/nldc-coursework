# ═══════════════════════════════════════════════════════════════════════════════
# Project constants
# ═══════════════════════════════════════════════════════════════════════════════

# ── Shared physics ──
const u0 = [0.05, 0.0, 0.0]   # initial condition (also used for bifurcation)
const X1_SLIP_THRESHOLD = 2.0                # threshold defining a stick-slip event
const WARMUP_IDX = 200                # skip first 200 post-transient steps (deprecated)
const WARMUP_T = 400.0                # skip first 400 t.u. as transient
const T_MAX = 4000.0                  # default integration time
const DT_SAVE = 0.1                   # default save interval
const ν_RAD = 0.001              # radiation damping for SDE runs
const σ_SDE = 0.01               # SDE noise amplitude on x₁ (Gualandi et al.)
const σ_SDE_X23 = 0.01           # SDE noise on x₂,x₃ — matched to σ_SDE for a like-for-like comparison
const NOISE_RATIO_X23 = 1.0       # dimensional 2/3 ratio (0.004/0.006) → ~1.0 after non-dim (different scales for y,u)

# ── Shared filter settings ──
const σ_OBS = 0.05               # observation noise std
const σ_PRIOR = 0.2              # prior std for deterministic truth
const σ_PRIOR_SDE = 0.1          # prior std for SDE truth

# ── IEnKF settings ──
const N_ENKF = 400               # ensemble size
const N_ITER_IENKF = 6           # Gauss-Newton iterations per analysis step
const ENKF_INFLATION = 1.05      # multiplicative covariance inflation
const N_SUBSTEPS = 10            # global ODE sub-steps for dense output
const N_SUBSTEPS_INTERNAL = 60    # ODE sub-steps inside ienkf_q_analysis! (stability)
const N_ITER_ESMDA = 4           # ES-MDA passes for event forecasting

# ── Shared RNG seeds ──
const RNG_SEED_SDE_ANALYSIS_BASE = 10_000
const RNG_SEED_SDE_DIVERGENCE_BASE = 20_000
const RNG_SEED_SDE_PUSH_BASE = 30_000
const RNG_SEED_BAYES_DET = 42
const RNG_SEED_BAYES_SDE = 123
const RNG_SEED_BAYES_SDE_X23 = 67
const RNG_SEED_EVENT_FC = 123
const RNG_SEED_EVENT_OBS = 42
const RNG_SEED_INTERVAL_OBS_BASE = 42

# ── Plotting colors ──
# Case identification
const COLOR_ODE = :royalblue
const COLOR_SDE = :crimson
const COLOR_SDE_X23 = :teal
# DA/filter roles
const COLOR_PRIOR = :royalblue       # prediction/prior distribution
const COLOR_POSTERIOR = :darkorange   # filter posterior
const COLOR_OBS = :dimgrey           # observation distribution
const COLOR_TRUTH = :black           # true state reference
# Ensemble/structural
const COLOR_ENSEMBLE = :steelblue    # ensemble members / attractor lines
const COLOR_MARKER = :gold           # start point markers
# Colormaps
const COLORMAP_ASSIM = :Purples
const COLORMAP_PHASE = :viridis      # 3D phase-plane depth
# Palettes
const STATE_COLORS = [COLOR_SDE, COLOR_ODE, COLOR_SDE_X23]
const ENSEMBLE_ALPHAS = [0.4, 0.65, 0.9]   # light→dark for increasing σ


# ── Section 2: SDE ensemble ──
const N_ENSEMBLE = 200
const T_SDE_START = 400.0
const T_SDE_END = 800.0
const σ_VALS = [0.005, 0.01, 0.02]
const SDE_DT = 0.001
const N_PUSH_ENSEMBLE = 500
const PUSH_SNAPSHOT_OFFSETS = [1.0, 20.0, 40.0, 60.0, 90.0]

# ── Sections 3+4: Bayesian DA ──
const N_OBS_BAYES = 50                 # total observations including spin-up
const DT_OBS_BAYES = 4                  # observation interval (time units)
const SPINUP_FRAC = 0.20               # fraction of obs discarded as filter spin-up

# ── Section 5: Event forecasting ──
const N_EVENTS = 15                 # events to assimilate
const N_OBS_PER_EVENT = 5
const DT_BURST = 2.0               # spacing within observation burst
const N_FORECAST = 5                  # future events to predict
const DT_SUB_MAX = 4.0               # max sub-step during assimilation
const DT_FORECAST_SUB = 2.0               # sub-step during forecast
const DT_OBS_REGULAR = 10.0              # regular observation spacing
const T_EVENT_WINDOW = 25.0              # prospective window for P(earthquake)

# ── Section 6: Bifurcation ──
const N_KAPPA = 1000
const KAPPA_LO = 0.20
const KAPPA_HI = 1.10

# ── Section 7: Predictability ──
const σ_INIT_PRED = 0.05              # initial distribution width
const DT_STEP_PRED = 5.0               # push-forward step size

# ── Section 8: Interval sensitivity ──
const N_OBS_IS = 20                # observations per interval experiment
const DT_OBS_VALUES = [1, 2, 4, 8, 16, 32, 64]
