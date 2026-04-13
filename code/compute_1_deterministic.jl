"""
Section 1: Deterministic ODE analysis — Lyapunov spectrum, correlation dimension.

Produces: data/deterministic.jld2
"""

using DifferentialEquations
using JLD2, Statistics, LinearAlgebra

include("src/SpringSlider.jl");
using .SpringSlider;
include("params.jl")

const DATA_DIR = joinpath(@__DIR__, "data")
mkpath(DATA_DIR)

println("── Section 1: Deterministic Analysis ──")

p = make_params()
println("  Parameters: β₁=$(p.β₁), β₂=$(p.β₂), ρ=$(p.ρ), κ=$(round(p.κ, digits=6)), v₀=$(p.v₀)")

# 1a. Integrate ODE
sol = solve(ODEProblem(ode!, u0, (0.0, 4000.0), p),
    Vern9(); abstol=1e-10, reltol=1e-10, saveat=0.1)
idx_post = findfirst(sol.t .>= 400.0)  # skip transient warm-up (t < 400)
t_det = sol.t[idx_post:end]
x_det = Array(sol)[:, idx_post:end]
println("  Post-transient trajectory: $(length(t_det)) steps")

# 1b. Lyapunov spectrum
println("  Computing Lyapunov spectrum...")
λ, λ_history = lyapunov_spectrum(p;
    tspan=(0.0, 4000.0), u0=u0, dt_reortho=1.0, transient=400.0,
    abstol=1e-10, reltol=1e-10)
λ_sorted = sort(λ; rev=true)
D_KY = kaplan_yorke_dim(λ_sorted)
println("  λ = $(round.(λ_sorted, digits=5)),  sum = $(round(sum(λ_sorted), digits=6))")
println("  D_KY = $(round(D_KY, digits=4)),  τ_L = $(round(1/λ_sorted[1], digits=3))")

# 1c. Correlation dimension
println("  Computing correlation dimension...")
traj = x_det'
T_theiler = theiler_window(x_det[1, :])
rng_idx = 1:100:size(x_det, 2)
dists_sample = [norm(x_det[:, i] - x_det[:, j]) for i in rng_idx, j in rng_idx if i != j]
d_max = maximum(dists_sample)
ε_vals = exp10.(range(log10(d_max * 1e-4), log10(d_max * 1.5), length=50))

n_keep = size(traj, 1)
d₂_tw, logC_tw, logε_tw, slope_region_tw = correlation_dimension(traj, ε_vals; theiler=T_theiler, n_subsample=n_keep)
d₂_no, logC_no, logε_no, slope_region_no = correlation_dimension(traj, ε_vals; theiler=0, n_subsample=n_keep)
println("  d₂ = $(round(d₂_tw, digits=4)) (Theiler=$T_theiler), $(round(d₂_no, digits=4)) (no Theiler)")

# 1d. Save
jldsave(joinpath(DATA_DIR, "deterministic.jld2");
    t=t_det, x=x_det, λ=λ_sorted, λ_history, D_KY,
    d₂_tw, d₂_no, T_theiler, logC_tw, logε_tw, logC_no, logε_no,
    slope_region_tw, slope_region_no)
println("  Saved deterministic.jld2")
