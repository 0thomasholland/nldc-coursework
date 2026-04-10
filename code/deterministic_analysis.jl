"""
Section 1: Deterministic ODE analysis of the two-state-variable spring-slider.

Produces:
  - Time series and 3D attractor plot
  - Lyapunov spectrum (QR method) + Kaplan-Yorke dimension
  - Correlation dimension (Grassberger-Procaccia) with and without Theiler window
  - Saves results to figures/ and data/

Run from the code/ directory:
  julia --project deterministic_analysis.jl
"""

using DifferentialEquations
using LinearAlgebra
using JLD2

include("src/SpringSlider.jl"); using .SpringSlider

# ---------------------------------------------------------------------------
# Output directories
# ---------------------------------------------------------------------------
const FIGURES_DIR = joinpath(@__DIR__, "..", "figures")
const PDF_DIR    = joinpath(@__DIR__, "..", "report", "figures")
const DATA_DIR    = joinpath(@__DIR__, "data")
mkpath(FIGURES_DIR)
mkpath(DATA_DIR)
set_pdf_dir(PDF_DIR)

# ---------------------------------------------------------------------------
# Logging: tee output to terminal + file
# ---------------------------------------------------------------------------
const _log_io = open(joinpath(DATA_DIR, "deterministic_log.txt"), "w")
tlog(args...) = (Base.println(args...); Base.println(_log_io, args...); flush(_log_io))

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
p = make_params()   # quasistatic (ν=0): pure Becker (2000) two-state spring-slider
tlog("Parameters:")
tlog("  β₁ = $(p.β₁),  β₂ = $(p.β₂),  ρ = $(p.ρ)")
tlog("  κ  = $(round(p.κ, digits=6))  (κ' = 0.8544)")
tlog("  v₀ = $(p.v₀)")

# ---------------------------------------------------------------------------
# 1. Integrate the ODE
# ---------------------------------------------------------------------------
tlog("\n--- Integrating deterministic ODE ---")
u0 = [0.05, 0.0, 0.0]
tspan = (0.0, 4000.0)
prob = ODEProblem(ode!, u0, tspan, p)
sol = solve(prob, Vern9(); abstol=1e-10, reltol=1e-10, saveat=0.1)

# Discard transient (first 400 time units)
t_full = sol.t
sol_arr = Array(sol)   # 3 × n_t
idx_post = findfirst(t_full .>= 400.0)
t = t_full[idx_post:end]
x = sol_arr[:, idx_post:end]
tlog("  Trajectory length post-transient: $(length(t)) steps")

# ---------------------------------------------------------------------------
# 2. Plots: time series and 3D attractor
# ---------------------------------------------------------------------------
tlog("\n--- Plotting time series and attractor ---")
plot_timeseries(t, x; outpath=joinpath(FIGURES_DIR, "fig1a_timeseries.png"))
plot_attractor(x; outpath=joinpath(FIGURES_DIR, "fig1b_attractor.png"))
tlog("  Saved fig1a_timeseries.png and fig1b_attractor.png")

# ---------------------------------------------------------------------------
# 3. Lyapunov spectrum
# ---------------------------------------------------------------------------
tlog("\n--- Computing Lyapunov spectrum ---")
λ, λ_history = lyapunov_spectrum(p;
                                  tspan=(0.0, 4000.0),
                                  u0=u0,
                                  dt_reortho=1.0,
                                  transient=400.0,
                                  abstol=1e-10,
                                  reltol=1e-10)
λ_sorted = sort(λ; rev=true)
D_KY = kaplan_yorke_dim(λ_sorted)

tlog("  Lyapunov exponents (sorted): $(round.(λ_sorted, digits=5))")
tlog("  Sum: $(round(sum(λ_sorted), digits=6))  (should be < 0 for dissipative system)")
tlog("  Kaplan-Yorke dimension: $(round(D_KY, digits=4))")
tlog("  Lyapunov time (1/λ₁):  $(round(1/λ_sorted[1], digits=3))")

plot_lyapunov(λ_history; outpath=joinpath(FIGURES_DIR, "fig1c_lyapunov.png"))
tlog("  Saved fig1c_lyapunov.png")

# ---------------------------------------------------------------------------
# 4. Correlation dimension
# ---------------------------------------------------------------------------
tlog("\n--- Computing correlation dimension ---")
traj = x'    # n_t × 3

# Theiler window from ACF of x₁
T_theiler = theiler_window(x[1, :])
tlog("  Theiler window: $T_theiler samples ($(T_theiler * 0.1) time units)")

# Attractor extent for ε range
rng_idx = 1:100:size(x, 2)
dists_sample = [norm(x[:, i] - x[:, j])
                for i in rng_idx, j in rng_idx if i != j]
d_max = maximum(dists_sample)
ε_vals = exp10.(range(log10(d_max * 0.001), log10(d_max * 0.5), length=30))

tlog("  With Theiler window...")
d₂_tw, logC_tw, logε_tw, sr_tw = correlation_dimension(traj, ε_vals; theiler=T_theiler)
tlog("  d₂ (with Theiler) = $(round(d₂_tw, digits=4))")

tlog("  Without Theiler window...")
d₂_no, logC_no, logε_no, sr_no = correlation_dimension(traj, ε_vals; theiler=0)
tlog("  d₂ (no Theiler)   = $(round(d₂_no, digits=4))")

plot_correlation_dim(logε_tw, logC_tw, sr_tw, d₂_tw;
                     theiler=T_theiler,
                     outpath=joinpath(FIGURES_DIR, "fig2a_corrDim_theiler.png"))
plot_correlation_dim(logε_no, logC_no, sr_no, d₂_no;
                     theiler=0,
                     outpath=joinpath(FIGURES_DIR, "fig2b_corrDim_noTheiler.png"))
tlog("  Saved correlation dimension figures")

# ---------------------------------------------------------------------------
# 5. Save results
# ---------------------------------------------------------------------------
tlog("\n--- Saving results ---")
jldsave(joinpath(DATA_DIR, "deterministic.jld2");
        t, x, λ=λ_sorted, λ_history, D_KY,
        d₂_tw, d₂_no, T_theiler,
        logC_tw, logε_tw, logC_no, logε_no)
tlog("  Saved deterministic.jld2")

tlog("\n=== Section 1 complete ===")
tlog("  λ₁ = $(round(λ_sorted[1], digits=5))")
tlog("  D_KY = $(round(D_KY, digits=4))")
tlog("  d₂  = $(round(d₂_tw, digits=4))  (with Theiler window)")
close(_log_io)
