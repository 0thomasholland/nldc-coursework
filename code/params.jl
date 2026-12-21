# ═══════════════════════════════════════════════════════════════════════════════
# Project constants
# ═══════════════════════════════════════════════════════════════════════════════

# SMOKE=1 shrinks every stage so that compute.jl can be checked in a few minutes.
const SMOKE = get(ENV, "SMOKE", "0") == "1"

# ── Shared physics ──
const u0 = [0.05, 0.0, 0.0]   # initial condition (also used for bifurcation)
const X1_SLIP_THRESHOLD = 2.0                # threshold defining a stick-slip event
const WARMUP_IDX = 200                # skip first 200 post-transient steps
const ν_RAD = 0.001              # radiation damping for SDE runs
const σ_SDE = 0.01               # SDE noise amplitude on x₁ (Gualandi et al.)
const σ_SDE_X23 = 0.01           # SDE noise on x₂,x₃ — matched to σ_SDE for a like-for-like comparison
const NOISE_RATIO_X23 = 1.0       # dimensional 2/3 ratio (0.004/0.006) → ~1.0 after non-dim (different scales for y,u)

# ── Shared filter settings ──
const σ_OBS = 0.05               # observation noise std
const σ_PRIOR = 1.5                # prior std
const N_SUBSTEPS = 10                 # prediction sub-steps per observation interval

const MIN_STEP_MASS = 1e-3            # restart the filter if a step keeps less mass than this

# ── Shared RNG seeds ──
const RNG_SEED_SDE_ANALYSIS_BASE = 10_000
const RNG_SEED_SDE_DIVERGENCE_BASE = 2000
const RNG_SEED_SDE_PUSH_BASE = 200_000   # clear of the ensemble seeds
const RNG_SEED_BAYES_DET = 42
const RNG_SEED_BAYES_SDE = 1233
const RNG_SEED_BAYES_SDE_X23 = 4566
const RNG_TRUTH_OFFSET = 1_000_000       # SDE truth and its observation noise use different streams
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

# ── Grid resolutions ──
const N_GRID = SMOKE ? 20 : 50                 # grid resolution (all stages)
const N_GRID_COARSE = SMOKE ? 20 : 50          # forecast grid — same resolution as assimilation

# ── Section 2: SDE ensemble ──
const N_ENSEMBLE = SMOKE ? 4 : 200
const T_SDE_START = 400.0
const T_SDE_END = 800.0

# ── Sections 3+4: Bayesian DA ──
const N_OBS_BAYES = SMOKE ? 5 : 40                 # number of observations
const DT_OBS_BAYES = 4                  # observation interval (time units)

# ── Section 5: Event forecasting ──
const N_EVENTS = SMOKE ? 2 : 15                 # events to assimilate
const N_OBS_PER_EVENT = 5
const DT_BURST = 2.0               # spacing within observation burst
const N_FORECAST = SMOKE ? 2 : 6                  # future events to predict
const DT_SUB_MAX = 4.0               # max sub-step during assimilation
const DT_FORECAST_SUB = 1.0               # sub-step during forecast
const DT_OBS_REGULAR = 10.0              # regular observation spacing
const T_EVENT_WINDOW = 25.0              # prospective window for P(earthquake)

# ── Section 6: Bifurcation ──
const N_KAPPA = SMOKE ? 20 : 1000
const KAPPA_LO = 0.20
const KAPPA_HI = 1.10
const T_BIF_END = 3000.0              # bifurcation ODE integration end
const T_BIF_TRANSIENT = 1000.0        # bifurcation warm-up period
const DT_BIF_SAVE = 0.05              # bifurcation solution save interval

# ── Section 7: Predictability ──
const σ_INIT_PRED = 0.05              # initial distribution width
const DT_STEP_PRED = 5.0               # push-forward step size

# ── Section 8: Interval sensitivity ──
const N_OBS_IS = SMOKE ? 3 : 20                # observations per interval experiment
const DT_OBS_VALUES = [1, 2, 4, 8, 16, 32, 64]

# ── Solver tolerances ──
const ABSTOL_TRAJ = 1e-10             # ODE trajectory and Lyapunov
const RELTOL_TRAJ = 1e-10
const ABSTOL_DA = 1e-8                # DA prediction step
const RELTOL_DA = 1e-8
const ABSTOL_FC = 1e-8                # forecast prediction step
const RELTOL_FC = 1e-8

# ── Integration time spans ──
const T_END = SMOKE ? 1500.0 : 50000.0                 # deterministic ODE integration end
const T_TRANSIENT = 400.0             # warm-up period (same time units)
const DT_SAVE = 0.1                   # solution save interval
const DT_REORTHO = 1.0                # Lyapunov re-orthogonalization interval

# ── SDE solver ──
const DT_SDE_FINE = 0.001             # EulerHeun step for SDE ensemble
const DT_SDE_BAYES = 0.0005           # EulerHeun step for DA/forecast SDE truth
const SDE_SIGMA_VALS = [0.005, 0.01, 0.02]   # noise levels for ensemble survey

# ── Phase-plane push ──
const PUSH_SNAPSHOT_OFFSETS = [1.0, 20.0, 40.0, 60.0, 90.0]
const N_PUSH_CLOUD = SMOKE ? 8 : 500

# ── Grid ──
const GRID_MARGIN = 0.2               # fractional padding on attractor bounding box
