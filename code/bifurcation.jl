"""
Extension: Bifurcation diagram over κ′.

Sweeps the dimensionless stiffness ratio κ′ from 0.5 to 1.3 (300 values).
For each κ′, integrates the deterministic ODE, discards the transient, and
records local maxima of x₁.  The resulting diagram reveals the period-doubling
route to chaos as κ′ decreases below the critical stiffness.

Run from the code/ directory (multi-threaded for speed):
  julia --project --threads=auto bifurcation.jl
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
const _log_io = open(joinpath(DATA_DIR, "bifurcation_log.txt"), "w")
tlog(args...) = (Base.println(args...); Base.println(_log_io, args...); flush(_log_io))
tlog("Threads available: $(Threads.nthreads())")

# ---------------------------------------------------------------------------
# Sweep settings
# ---------------------------------------------------------------------------
const N_KAPPA    = 1000
const KAPPA_LO   = 0.20
const KAPPA_HI   = 1.10
const T_TOTAL    = 3000.0
const T_TRANSIENT = 1000.0  # discard this initial segment
const SAVEAT     = 0.05
const U0         = [0.05, 0.0, 0.0]

kappa_prime_vals = LinRange(KAPPA_LO, KAPPA_HI, N_KAPPA)

tlog("κ′ sweep: $(KAPPA_LO) → $(KAPPA_HI),  N = $N_KAPPA")
tlog("Integration: t ∈ [0, $T_TOTAL],  transient discarded up to $T_TRANSIENT")

# ---------------------------------------------------------------------------
# Local maxima detection
# ---------------------------------------------------------------------------
function find_local_maxima(x1::AbstractVector)
    maxima = Float64[]
    for i in 2:length(x1)-1
        if x1[i] > x1[i-1] && x1[i] >= x1[i+1]
            push!(maxima, x1[i])
        end
    end
    return maxima
end

# ---------------------------------------------------------------------------
# Parallel sweep
# ---------------------------------------------------------------------------
maxima_by_kappa = Vector{Vector{Float64}}(undef, N_KAPPA)

tlog("Running sweep (threaded)...")
Threads.@threads for idx in 1:N_KAPPA
    κp = kappa_prime_vals[idx]
    p  = make_params(; κ_prime=κp)
    prob = ODEProblem(ode!, float.(U0), (0.0, T_TOTAL), p)
    sol  = solve(prob, Vern9();
        abstol=1e-8, reltol=1e-8,
        saveat=SAVEAT, verbose=false)

    # Extract post-transient x₁
    post_idx = findfirst(sol.t .>= T_TRANSIENT)
    if isnothing(post_idx)
        maxima_by_kappa[idx] = Float64[]
        continue
    end
    x1_post = [u[1] for u in sol.u[post_idx:end]]
    maxima_by_kappa[idx] = find_local_maxima(x1_post)
end

tlog("Sweep complete.")
tlog("  κ′ values with ≥1 maximum: $(count(m -> !isempty(m), maxima_by_kappa))")

# Summary statistics
n_maxima_per_kappa = length.(maxima_by_kappa)
for i in [1, 75, 150, 225, 300]
    κp   = kappa_prime_vals[i]
    nmx  = n_maxima_per_kappa[i]
    uniq = nmx > 0 ? length(unique(round.(maxima_by_kappa[i]; digits=3))) : 0
    tlog("  κ′ = $(round(κp, digits=4)):  $nmx maxima,  $uniq distinct (3 dp)")
end

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
tlog("\n--- Plotting ---")
plot_bifurcation(collect(kappa_prime_vals), maxima_by_kappa;
    κ_default=0.8544,
    outpath=joinpath(FIGURES_DIR, "figE1_bifurcation.png"))
tlog("  Saved figE1_bifurcation.png")

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
jldsave(joinpath(DATA_DIR, "bifurcation.jld2");
    kappa_prime_vals = collect(kappa_prime_vals),
    maxima_by_kappa)
tlog("  Saved bifurcation.jld2")

tlog("\n=== Bifurcation complete ===")
close(_log_io)
