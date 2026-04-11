"""
Section 7: Predictability horizon — entropy growth under Liouville push-forward.

Requires: data/deterministic.jld2
Produces: data/predictability.jld2
"""

using DifferentialEquations
using JLD2, Statistics, ProgressMeter

include("src/SpringSlider.jl");
using .SpringSlider;
include("params.jl")

const DATA_DIR = joinpath(@__DIR__, "data")

println("── Section 7: Predictability Horizon ──")

# Load deterministic trajectory
d = jldopen(joinpath(DATA_DIR, "deterministic.jld2"), "r")
x_det = d["x"];
λ_sorted = d["λ"];
close(d)

p = make_params()
λ₁ = λ_sorted[1]
τ_L = 1 / λ₁
println("  λ₁ = $(round(λ₁, digits=6)),  τ_L = $(round(τ_L, digits=1))")

x1n_pr, x2n_pr, x3n_pr, _ = make_grid(x_det'; n_per_axis=N_GRID_COARSE, margin=0.2)
println("  Grid: $(N_GRID_COARSE)³ = $(N_GRID_COARSE^3) points")

# Climate entropy
H_climate = attractor_entropy(x_det, x1n_pr, x2n_pr, x3n_pr)
println("  H_∞ = $(round(H_climate, digits=4)) nats")

# Initial distribution: narrow Gaussian on attractor
u0_idx_pred = round(Int, size(x_det, 2) * 0.25)
μ_init_pred = x_det[:, u0_idx_pred]
p_init_pred = gaussian_prior(x1n_pr, x2n_pr, x3n_pr, μ_init_pred, σ_INIT_PRED)
H0 = differential_entropy(p_init_pred, x1n_pr, x2n_pr, x3n_pr)
println("  H₀ = $(round(H0, digits=4)),  μ_init = $(round.(μ_init_pred, digits=4))")

# Push-forward loop
T_MAX_PRED = 4.0 * τ_L
N_STEPS_PRED = round(Int, T_MAX_PRED / DT_STEP_PRED)
println("  Push-forward: DT=$DT_STEP_PRED, T_MAX=$(round(T_MAX_PRED, digits=1)), N=$N_STEPS_PRED")

t_vals_pred = Float64[0.0]
entropy_vals = Float64[H0]

p_current_pr = copy(p_init_pred)
p_next_pr = similar(p_current_pr)

prog_pred = Progress(N_STEPS_PRED, 1, "  Push-forward: ")
for step_pr in 1:N_STEPS_PRED
    predict_step!(p_next_pr, p_current_pr, x1n_pr, x2n_pr, x3n_pr, p, DT_STEP_PRED;
        abstol=1e-7, reltol=1e-7)
    H_t = differential_entropy(p_next_pr, x1n_pr, x2n_pr, x3n_pr)
    push!(t_vals_pred, step_pr * DT_STEP_PRED)
    push!(entropy_vals, H_t)
    copy!(p_current_pr, p_next_pr)
    next!(prog_pred; showvalues=[(:H, round(H_t, digits=4))])
end

# Predictability horizon T★
H_threshold = H0 + (1 - 1 / exp(1)) * (H_climate - H0)
T_star_idx = findfirst(entropy_vals .>= H_threshold)
T_star = isnothing(T_star_idx) ? NaN : t_vals_pred[T_star_idx]
println("  T★ = $(round(T_star, digits=1)),  τ_L = $(round(τ_L, digits=1))")

n_fit = max(2, round(Int, 0.2 * N_STEPS_PRED))
slope_fit = (entropy_vals[n_fit+1] - entropy_vals[1]) / t_vals_pred[n_fit+1]
println("  Measured dH/dt (early) = $(round(slope_fit, digits=6))  vs  λ₁ = $(round(λ₁, digits=6))")

jldsave(joinpath(DATA_DIR, "predictability.jld2");
    t_vals=t_vals_pred, entropy_vals, λ₁, H_climate, H0, T_star, τ_L,
    σ_INIT=σ_INIT_PRED, μ_init=μ_init_pred, DT_STEP=DT_STEP_PRED)
println("  Saved predictability.jld2")
