"""
Extension: Predictability horizon via entropy growth.

Starting from a localised Gaussian distribution on the attractor, the grid-based
push-forward operator advances the PDF without observations.  The differential
entropy H(t) = -∫ p log p dV is computed at each step:

  • Initially H grows linearly at rate λ₁ (the leading Lyapunov exponent).
  • Eventually H saturates at H_∞, the climate (attractor-measure) entropy.
  • The predictability horizon T★ is the lead time at which
    H(T★) = H_∞ - (H_∞ - H₀)/e, i.e. ≈ 63% of the way to saturation.

T★ is compared to 1/λ₁ (the Lyapunov time) and to the observation interval
at which filter skill drops in interval_sensitivity.jl.

Run from the code/ directory (multi-threaded):
  julia --project --threads=auto predictability.jl
"""

using DifferentialEquations, JLD2, Statistics

include("src/SpringSlider.jl"); using .SpringSlider

const FIGURES_DIR = joinpath(@__DIR__, "..", "figures")
const PDF_DIR    = joinpath(@__DIR__, "..", "report", "figures")
const DATA_DIR    = joinpath(@__DIR__, "data")
mkpath(FIGURES_DIR)
mkpath(DATA_DIR)
set_pdf_dir(PDF_DIR)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
const _log_io = open(joinpath(DATA_DIR, "predictability_log.txt"), "w")
tlog(args...) = (Base.println(args...); Base.println(_log_io, args...); flush(_log_io))
tlog("Threads available: $(Threads.nthreads())")

# ---------------------------------------------------------------------------
# Load deterministic trajectory and Lyapunov exponent
# ---------------------------------------------------------------------------
det_file = joinpath(DATA_DIR, "deterministic.jld2")
if !isfile(det_file)
    error("Run deterministic_analysis.jl first to generate deterministic.jld2")
end
jldopen(det_file, "r") do f
    global t_det = f["t"]
    global x_det = f["x"]
    global λ_det = f["λ"]
end
λ₁ = λ_det[1]
τ_L = 1 / λ₁
tlog("λ₁ = $(round(λ₁, digits=6)),  Lyapunov time τ_L = $(round(τ_L, digits=1))")

# ---------------------------------------------------------------------------
# Grid: coarser than the Bayes sections for speed (30³ = 27000 points)
# ---------------------------------------------------------------------------
const N_GRID = 30

traj_full = x_det'
x1_nodes, x2_nodes, x3_nodes, dx = make_grid(traj_full; n_per_axis=N_GRID, margin=0.2)
tlog("Grid: $(N_GRID)³ = $(N_GRID^3) points")
tlog("  x₁: [$(round(x1_nodes[1],digits=3)), $(round(x1_nodes[end],digits=3))]")
tlog("  x₂: [$(round(x2_nodes[1],digits=3)), $(round(x2_nodes[end],digits=3))]")
tlog("  x₃: [$(round(x3_nodes[1],digits=3)), $(round(x3_nodes[end],digits=3))]")

# ---------------------------------------------------------------------------
# Climate entropy: entropy of the attractor measure (long-run baseline H_∞)
# ---------------------------------------------------------------------------
tlog("\n--- Computing attractor (climate) entropy ---")
H_climate = attractor_entropy(x_det, x1_nodes, x2_nodes, x3_nodes)
tlog("  H_∞ = $(round(H_climate, digits=4))  nats")

# ---------------------------------------------------------------------------
# Initial distribution: narrow Gaussian centred on an attractor point
# ---------------------------------------------------------------------------
const σ_INIT = 0.05   # half the observation noise — tight but resolvable on the grid

# Choose a starting point on the attractor: mid-trajectory after transient
u0_idx = round(Int, size(x_det, 2) * 0.25)
μ_init = x_det[:, u0_idx]
tlog("\n--- Initial distribution ---")
tlog("  μ_init = $(round.(μ_init, digits=4)),  σ = $σ_INIT")

p = make_params()
p_init = gaussian_prior(x1_nodes, x2_nodes, x3_nodes, μ_init, σ_INIT)
H0     = differential_entropy(p_init, x1_nodes, x2_nodes, x3_nodes)
tlog("  Initial entropy H₀ = $(round(H0, digits=4))  nats  (climate: $(round(H_climate, digits=4)))")

# ---------------------------------------------------------------------------
# Push-forward loop
# Each step advances the PDF by DT_STEP without any observation.
# We record H(t) at each step.
# ---------------------------------------------------------------------------
const DT_STEP  = 5.0          # time advance per step (≈ 0.025 τ_L)
const T_MAX    = 4.0 * τ_L    # total forecast horizon
const N_STEPS  = round(Int, T_MAX / DT_STEP)

tlog("\n--- Push-forward entropy tracking ---")
tlog("  DT_STEP = $DT_STEP,  T_MAX = $(round(T_MAX, digits=1)),  N_STEPS = $N_STEPS")

t_vals      = Float64[0.0]
entropy_vals = Float64[H0]

p_current = copy(p_init)
p_next    = similar(p_current)

for step in 1:N_STEPS
    predict_step!(p_next, p_current, x1_nodes, x2_nodes, x3_nodes, p, DT_STEP;
        abstol=1e-7, reltol=1e-7)
    H_t = differential_entropy(p_next, x1_nodes, x2_nodes, x3_nodes)
    push!(t_vals, step * DT_STEP)
    push!(entropy_vals, H_t)
    copy!(p_current, p_next)

    if step % 10 == 0
        tlog("  step $(lpad(step,4)) / $N_STEPS  t = $(round(step*DT_STEP, digits=1))  H = $(round(H_t, digits=4))")
    end
end

# ---------------------------------------------------------------------------
# Predictability horizon T★: lead time at which H crosses 63% of H_∞ − H₀
# (1 − 1/e rule, analogous to a 1/e decay time)
# ---------------------------------------------------------------------------
H_threshold = H0 + (1 - 1/exp(1)) * (H_climate - H0)
T_star_idx  = findfirst(entropy_vals .>= H_threshold)
T_star      = isnothing(T_star_idx) ? NaN : t_vals[T_star_idx]

tlog("\n--- Predictability horizon ---")
tlog("  H₀         = $(round(H0, digits=4))")
tlog("  H_∞        = $(round(H_climate, digits=4))")
tlog("  H threshold (63%) = $(round(H_threshold, digits=4))")
tlog("  T★         = $(round(T_star, digits=1))  time units")
tlog("  τ_L        = $(round(τ_L, digits=1))  time units")
isnan(T_star) || tlog("  T★ / τ_L   = $(round(T_star / τ_L, digits=2))")

# Initial entropy growth rate (fit to first 20% of trajectory before saturation)
n_fit  = max(2, round(Int, 0.2 * N_STEPS))
slope_fit = (entropy_vals[n_fit+1] - entropy_vals[1]) / t_vals[n_fit+1]
tlog("  Measured dH/dt (early) = $(round(slope_fit, digits=6))  vs  λ₁ = $(round(λ₁, digits=6))")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
tlog("\n--- Plotting ---")
plot_predictability(t_vals, entropy_vals, λ₁, H_climate;
    outpath=joinpath(FIGURES_DIR, "figE3_predictability.png"))
tlog("  Saved figE3_predictability.png")

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
jldsave(joinpath(DATA_DIR, "predictability.jld2");
    t_vals, entropy_vals, λ₁, H_climate, H0, T_star, τ_L,
    σ_INIT, μ_init, DT_STEP)
tlog("  Saved predictability.jld2")

tlog("\n=== Predictability complete ===")
close(_log_io)
