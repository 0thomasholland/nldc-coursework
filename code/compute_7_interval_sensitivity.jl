"""
Section 8: Observation interval sensitivity — grid filter + EnKF across 7 intervals.

Requires: data/deterministic.jld2
Produces: data/interval_sensitivity.jld2
"""

using DifferentialEquations
using JLD2, Statistics, Random, ProgressMeter

include("src/SpringSlider.jl");
using .SpringSlider;
include("params.jl")

const DATA_DIR = joinpath(@__DIR__, "data")

println("── Section 8: Interval Sensitivity ──")

# Load deterministic trajectory
d = jldopen(joinpath(DATA_DIR, "deterministic.jld2"), "r")
t_det = d["t"];
x_det = d["x"];
λ_sorted = d["λ"];
close(d)

p = make_params()
dt_det = t_det[2] - t_det[1]
τ_L = 1 / λ_sorted[1]

println("  τ_L = $(round(τ_L, digits=2))")
println("  Δt_obs values: $DT_OBS_VALUES")

# Slip detection for observation window
slip_search_is = findfirst(x_det[1, WARMUP_IDX:end] .>= X1_SLIP_THRESHOLD)
largest_stride_is = round(Int, maximum(DT_OBS_VALUES) / dt_det)
T_START_IDX_IS = if !isnothing(slip_search_is)
    max(1, slip_search_is + WARMUP_IDX - 1 - 3 * largest_stride_is)
else
    500
end
println("  T_START_IDX = $T_START_IDX_IS (t = $(round(t_det[T_START_IDX_IS], digits=1)))")

max_end_idx = T_START_IDX_IS + largest_stride_is * N_OBS_IS
@assert max_end_idx <= length(t_det) "Trajectory too short for requested N_OBS × max(DT_OBS)"

# Grid (shared across all intervals)
x1n_is, x2n_is, x3n_is, _ = make_grid(x_det'; n_per_axis=N_GRID_COARSE, margin=0.2)
println("  Grid: $(N_GRID_COARSE)³ = $(N_GRID_COARSE^3) points")

# Common prior
p_prior_ref_is = gaussian_prior(x1n_is, x2n_is, x3n_is, [0.0, 0.0, 0.0], σ_PRIOR)

# Result containers
n_vals_is = length(DT_OBS_VALUES)
grid_rmse = fill(NaN, n_vals_is)
grid_spread = fill(NaN, n_vals_is)
grid_zstd = fill(NaN, n_vals_is)
grid_skill = fill(NaN, n_vals_is)
enkf_rmse = fill(NaN, n_vals_is)
enkf_spread = fill(NaN, n_vals_is)
enkf_zstd = fill(NaN, n_vals_is)
enkf_rank = fill(NaN, n_vals_is)

prog_is = Progress(n_vals_is, 1, "  Interval sensitivity: ")
for (idt, dt_obs) in enumerate(DT_OBS_VALUES)
    println("\n  ━━━ dt_obs = $dt_obs  ($(round(dt_obs/τ_L, sigdigits=3)) τ_L) ━━━")

    stride_is = round(Int, dt_obs / dt_det)
    dt_sub_is = dt_obs / N_SUBSTEPS
    obs_indices_is = T_START_IDX_IS .+ stride_is .* (0:N_OBS_IS)
    x_true_obs_is = x_det[:, obs_indices_is[2:end]]

    rng_obs_is = Random.MersenneTwister(RNG_SEED_INTERVAL_OBS_BASE + idt)
    y_obs_is = x_true_obs_is[1, :] .+ σ_OBS .* randn(rng_obs_is, N_OBS_IS)

    # ── Grid-based Bayesian filter ──
    p_current_is = copy(p_prior_ref_is)
    p_pred_is = similar(p_current_is)
    p_sub_is = similar(p_current_is)
    p_post_is = similar(p_current_is)

    g_mean_x1 = Float64[]
    g_std_x1 = Float64[]
    g_skill = Float64[]
    grid_ok = true

    for n in 1:N_OBS_IS
        copy!(p_sub_is, p_current_is)
        for _ in 1:N_SUBSTEPS
            predict_step!(p_pred_is, p_sub_is, x1n_is, x2n_is, x3n_is,
                p, dt_sub_is; abstol=1e-8, reltol=1e-8)
            copy!(p_sub_is, p_pred_is)
        end

        if maximum(p_pred_is) < 1e-30  # density collapsed: all mass left the grid
            println("    WARNING: grid density collapsed at obs $n")
            grid_ok = false
            break
        end

        analysis_step!(p_post_is, p_pred_is, x1n_is, x2n_is, x3n_is, y_obs_is[n], σ_OBS)
        μ_po, σ²_po = posterior_mean_var(p_post_is, x1n_is, x2n_is, x3n_is)
        push!(g_mean_x1, μ_po[1])
        push!(g_std_x1, sqrt(max(σ²_po[1], 1e-30)))  # floor prevents sqrt(negative) from numerics
        push!(g_skill, true_state_quantile(p_post_is, x1n_is, x2n_is, x3n_is, x_true_obs_is[:, n]))
        copy!(p_current_is, p_post_is)
    end

    if grid_ok && length(g_mean_x1) == N_OBS_IS
        z_grid = (x_true_obs_is[1, :] .- g_mean_x1) ./ g_std_x1
        grid_rmse[idt] = sqrt(mean((g_mean_x1 .- x_true_obs_is[1, :]) .^ 2))
        grid_spread[idt] = mean(g_std_x1)
        grid_zstd[idt] = std(z_grid)
        grid_skill[idt] = mean(g_skill)
        println("    [Grid] RMSE=$(round(grid_rmse[idt],digits=4))  spread=$(round(grid_spread[idt],digits=4))  z-std=$(round(grid_zstd[idt],digits=4))")
    end

    # ── Ensemble Kalman Filter ──
    rng_enkf = Random.MersenneTwister(RNG_SEED_INTERVAL_ENKF_BASE + idt)
    ensemble = init_ensemble([0.0, 0.0, 0.0], σ_PRIOR, N_ENSEMBLE; rng=rng_enkf)

    e_mean_x1 = Float64[]
    e_std_x1 = Float64[]
    e_rank = Float64[]

    for n in 1:N_OBS_IS
        enkf_predict!(ensemble, p, dt_obs; abstol=1e-8, reltol=1e-8)
        enkf_analysis!(ensemble, y_obs_is[n], σ_OBS; rng=rng_enkf)
        μ_e, σ²_e = ensemble_mean_var(ensemble)
        push!(e_mean_x1, μ_e[1])
        push!(e_std_x1, sqrt(max(σ²_e[1], 1e-30)))
        push!(e_rank, enkf_rank_fraction(ensemble, x_true_obs_is[:, n]))
    end

    z_enkf = (x_true_obs_is[1, :] .- e_mean_x1) ./ e_std_x1
    enkf_rmse[idt] = sqrt(mean((e_mean_x1 .- x_true_obs_is[1, :]) .^ 2))
    enkf_spread[idt] = mean(e_std_x1)
    enkf_zstd[idt] = std(z_enkf)
    enkf_rank[idt] = mean(e_rank)
    println("    [EnKF] RMSE=$(round(enkf_rmse[idt],digits=4))  spread=$(round(enkf_spread[idt],digits=4))  z-std=$(round(enkf_zstd[idt],digits=4))")
    next!(prog_is)
end

jldsave(joinpath(DATA_DIR, "interval_sensitivity.jld2");
    dt_obs_values=DT_OBS_VALUES, tau_L=τ_L,
    grid_rmse, grid_spread, grid_zstd, grid_skill,
    enkf_rmse, enkf_spread, enkf_zstd, enkf_rank)
println("  Saved interval_sensitivity.jld2")

# Summary table
println("\n── Interval Sensitivity Summary ──")
println("  dt_obs  dt/τL     Grid RMSE  EnKF RMSE")
for (idt, dt_obs) in enumerate(DT_OBS_VALUES)
    ratio = round(dt_obs / τ_L, sigdigits=3)
    gr = isnan(grid_rmse[idt]) ? "  NaN    " : lpad(round(grid_rmse[idt], digits=4), 9)
    er = lpad(round(enkf_rmse[idt], digits=4), 9)
    println("  $dt_obs\t$ratio\t$gr  $er")
end
