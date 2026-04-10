"""
Extensions 1 & 2: Observation interval sensitivity + EnKF comparison.

For each Δt_obs ∈ {1, 2, 4, 8, 16, 32, 64} time units, two filters are run
on the same deterministic truth and noisy observations:

  1. Grid-based exact Bayesian filter (existing infrastructure, 30³ grid)
  2. Ensemble Kalman Filter (200 members, perturbed-observations update)

Metrics collected per interval and per method:
  - RMSE of posterior mean x₁ vs true x₁  (averaged over N_OBS observations)
  - Mean posterior spread (std x₁)
  - Std of z-scores  (≈1 for a well-calibrated filter)
  - Tracking skill / rank fraction

The resulting figure (fig6_interval_sensitivity.png) shows how filter skill
degrades as the observation interval grows from sub- to super-Lyapunov timescales.

Run with multiple threads for the grid filter prediction step:
  julia --project --threads=auto interval_sensitivity.jl
"""

using DifferentialEquations, JLD2, Statistics, LinearAlgebra, Random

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
const _log_io = open(joinpath(DATA_DIR, "interval_sensitivity_log.txt"), "w")
tlog(args...) = (Base.println(args...); Base.println(_log_io, args...); flush(_log_io))
tlog("Threads available: $(Threads.nthreads())")

# ---------------------------------------------------------------------------
# Load deterministic trajectory and Lyapunov time
# ---------------------------------------------------------------------------
det_file = joinpath(DATA_DIR, "deterministic.jld2")
isfile(det_file) || error("Run deterministic_analysis.jl first to generate deterministic.jld2")

jldopen(det_file, "r") do f
    global t_det = f["t"]
    global x_det = f["x"]
    global λ_det = f["λ"]
end
λ₁  = λ_det[1]
τ_L = 1.0 / λ₁
dt_det = t_det[2] - t_det[1]   # = 0.1
tlog("Lyapunov time τ_L = $(round(τ_L, digits=2))")

# ---------------------------------------------------------------------------
# Experimental settings (shared across all intervals)
# ---------------------------------------------------------------------------
p = make_params()

const N_OBS         = 20      # observations per filter run
const N_SUBSTEPS    = 10      # grid filter sub-steps per observation interval
const N_ENS         = 200     # EnKF ensemble size
const N_GRID        = 30      # grid points per axis (30³ = 27 000; faster than 50³)
const σ_OBS         = 0.05    # observation noise std (same as existing scripts)
const σ_PRIOR       = 1.5     # prior std (same as existing scripts)

const DT_OBS_VALUES = [1, 2, 4, 8, 16, 32, 64]   # time units

# ---------------------------------------------------------------------------
# Fixed observation window start (same slip-detection logic as bayes_deterministic.jl)
# The window must fit for the largest interval: 64 × 20 = 1280 time units.
# Available post-transient trajectory: ~3600 time units. No issue.
# ---------------------------------------------------------------------------
const X1_SLIP_THRESHOLD = 2.0
const WARMUP_IDX        = 200

slip_search = findfirst(x_det[1, WARMUP_IDX:end] .>= X1_SLIP_THRESHOLD)
# Offset by 3 × largest stride so the slip event falls within all observation windows
largest_stride = round(Int, maximum(DT_OBS_VALUES) / dt_det)
T_START_IDX = if !isnothing(slip_search)
    slip_idx_abs = slip_search + WARMUP_IDX - 1
    max(1, slip_idx_abs - 3 * largest_stride)
else
    500
end
tlog("T_START_IDX = $T_START_IDX  (t = $(round(t_det[T_START_IDX], digits=1)))")

# Sanity-check: window for the largest interval fits in the trajectory
max_end_idx = T_START_IDX + largest_stride * N_OBS
@assert max_end_idx <= length(t_det) "Trajectory too short for requested N_OBS × max(DT_OBS)"

# ---------------------------------------------------------------------------
# Build grid once — same for all interval experiments
# ---------------------------------------------------------------------------
traj_full = x_det'   # n_t × 3
x1_nodes, x2_nodes, x3_nodes, dx = make_grid(traj_full; n_per_axis=N_GRID, margin=0.2)
dx1, dx2, dx3 = step(x1_nodes), step(x2_nodes), step(x3_nodes)
tlog("\nGrid: $(N_GRID)³ = $(N_GRID^3) points")
tlog("  x₁: [$(round(x1_nodes[1],digits=3)), $(round(x1_nodes[end],digits=3))]")

# ---------------------------------------------------------------------------
# Common prior — same initial condition for all experiments
# ---------------------------------------------------------------------------
μ_prior    = [0.0, 0.0, 0.0]
p_prior_ref = gaussian_prior(x1_nodes, x2_nodes, x3_nodes, μ_prior, σ_PRIOR)
tlog("Prior: N($(μ_prior), $(σ_PRIOR)²I)")

# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
n_vals = length(DT_OBS_VALUES)

grid_rmse    = fill(NaN, n_vals)
grid_spread  = fill(NaN, n_vals)
grid_zstd    = fill(NaN, n_vals)
grid_skill   = fill(NaN, n_vals)

enkf_rmse    = fill(NaN, n_vals)
enkf_spread  = fill(NaN, n_vals)
enkf_zstd    = fill(NaN, n_vals)
enkf_rank    = fill(NaN, n_vals)

# ---------------------------------------------------------------------------
# Main loop over observation intervals
# ---------------------------------------------------------------------------
for (idt, dt_obs) in enumerate(DT_OBS_VALUES)
    tlog("\n━━━ dt_obs = $dt_obs  ($(round(dt_obs/τ_L, sigdigits=3)) τ_L) ━━━")

    stride      = round(Int, dt_obs / dt_det)
    dt_sub      = dt_obs / N_SUBSTEPS
    obs_indices = T_START_IDX .+ stride .* (0:N_OBS)

    x_true_obs = x_det[:, obs_indices[2:end]]   # 3 × N_OBS (true states at obs times)

    # Same noisy observations for both methods (seed fixed per interval)
    rng_obs = Random.MersenneTwister(42 + idt)
    y_obs   = x_true_obs[1, :] .+ σ_OBS .* randn(rng_obs, N_OBS)

    # ── Grid-based Bayesian filter ──────────────────────────────────────────
    tlog("  [Grid] N_SUBSTEPS=$(N_SUBSTEPS), dt_sub=$(round(dt_sub, digits=3))")

    p_current = copy(p_prior_ref)
    p_pred    = similar(p_current)
    p_sub     = similar(p_current)
    p_post    = similar(p_current)

    g_mean_x1  = Float64[]
    g_std_x1   = Float64[]
    g_skill    = Float64[]
    grid_ok    = true

    for n in 1:N_OBS
        # Prediction: N_SUBSTEPS sub-steps of dt_sub each
        copy!(p_sub, p_current)
        for _ in 1:N_SUBSTEPS
            predict_step!(p_pred, p_sub, x1_nodes, x2_nodes, x3_nodes,
                          p, dt_sub; abstol=1e-8, reltol=1e-8)
            copy!(p_sub, p_pred)
        end

        # Density-leak guard: if mass is effectively zero the filter has collapsed
        if maximum(p_pred) < 1e-30
            tlog("    WARNING: grid density collapsed at obs $n — recording NaN")
            grid_ok = false
            break
        end

        # Analysis
        analysis_step!(p_post, p_pred, x1_nodes, x2_nodes, x3_nodes, y_obs[n], σ_OBS)

        μ_po, σ²_po = posterior_mean_var(p_post, x1_nodes, x2_nodes, x3_nodes)
        push!(g_mean_x1, μ_po[1])
        push!(g_std_x1, sqrt(max(σ²_po[1], 1e-30)))
        push!(g_skill, true_state_quantile(p_post, x1_nodes, x2_nodes, x3_nodes,
                                            x_true_obs[:, n]))
        copy!(p_current, p_post)
    end

    if grid_ok && length(g_mean_x1) == N_OBS
        z_grid           = (x_true_obs[1, :] .- g_mean_x1) ./ g_std_x1
        grid_rmse[idt]   = sqrt(mean((g_mean_x1 .- x_true_obs[1, :]) .^ 2))
        grid_spread[idt] = mean(g_std_x1)
        grid_zstd[idt]   = std(z_grid)
        grid_skill[idt]  = mean(g_skill)
        tlog("  [Grid] RMSE=$(round(grid_rmse[idt],digits=4))  " *
             "spread=$(round(grid_spread[idt],digits=4))  " *
             "z-std=$(round(grid_zstd[idt],digits=4))  " *
             "skill=$(round(grid_skill[idt],digits=3))")
    end

    # ── Ensemble Kalman Filter ──────────────────────────────────────────────
    tlog("  [EnKF] N_ENS=$(N_ENS)")

    rng_enkf = Random.MersenneTwister(1000 + idt)
    ensemble = init_ensemble(μ_prior, σ_PRIOR, N_ENS; rng=rng_enkf)

    e_mean_x1 = Float64[]
    e_std_x1  = Float64[]
    e_rank    = Float64[]

    for n in 1:N_OBS
        # Predict: each member integrated forward by the full dt_obs
        enkf_predict!(ensemble, p, dt_obs; abstol=1e-8, reltol=1e-8)
        # Analyse: perturbed-observations update for scalar obs of x₁
        enkf_analysis!(ensemble, y_obs[n], σ_OBS; rng=rng_enkf)

        μ_e, σ²_e = ensemble_mean_var(ensemble)
        push!(e_mean_x1, μ_e[1])
        push!(e_std_x1, sqrt(max(σ²_e[1], 1e-30)))
        push!(e_rank, enkf_rank_fraction(ensemble, x_true_obs[:, n]))
    end

    z_enkf          = (x_true_obs[1, :] .- e_mean_x1) ./ e_std_x1
    enkf_rmse[idt]   = sqrt(mean((e_mean_x1 .- x_true_obs[1, :]) .^ 2))
    enkf_spread[idt] = mean(e_std_x1)
    enkf_zstd[idt]   = std(z_enkf)
    enkf_rank[idt]   = mean(e_rank)
    tlog("  [EnKF] RMSE=$(round(enkf_rmse[idt],digits=4))  " *
         "spread=$(round(enkf_spread[idt],digits=4))  " *
         "z-std=$(round(enkf_zstd[idt],digits=4))  " *
         "rank=$(round(enkf_rank[idt],digits=3))")
end

# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------
jldsave(joinpath(DATA_DIR, "interval_sensitivity.jld2");
    dt_obs_values = DT_OBS_VALUES,
    tau_L         = τ_L,
    grid_rmse, grid_spread, grid_zstd, grid_skill,
    enkf_rmse, enkf_spread, enkf_zstd, enkf_rank)
tlog("\nSaved interval_sensitivity.jld2")

# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
tlog("\n── Summary ──────────────────────────────────────────────────────────────")
tlog("  dt_obs  dt/τL     Grid RMSE  Grid spread  Grid z-std | " *
     "EnKF RMSE  EnKF spread  EnKF z-std")
for (idt, dt_obs) in enumerate(DT_OBS_VALUES)
    ratio = round(dt_obs / τ_L, sigdigits=3)
    gr = isnan(grid_rmse[idt]) ? "  NaN    " : lpad(round(grid_rmse[idt], digits=4), 9)
    gs = isnan(grid_spread[idt]) ? "  NaN    " : lpad(round(grid_spread[idt], digits=4), 9)
    gz = isnan(grid_zstd[idt]) ? "  NaN    " : lpad(round(grid_zstd[idt], digits=4), 9)
    er = lpad(round(enkf_rmse[idt], digits=4), 9)
    es = lpad(round(enkf_spread[idt], digits=4), 9)
    ez = lpad(round(enkf_zstd[idt], digits=4), 9)
    tlog("  $dt_obs\t$ratio\t$gr  $gs  $gz | $er  $es  $ez")
end

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
tlog("\n--- Plotting ---")
plot_interval_sensitivity(
    DT_OBS_VALUES, τ_L,
    grid_rmse,  enkf_rmse,
    grid_spread, enkf_spread,
    grid_zstd,   enkf_zstd;
    outpath=joinpath(FIGURES_DIR, "fig6_interval_sensitivity.png"))
tlog("Saved fig6_interval_sensitivity.png")

tlog("\n=== Interval sensitivity study complete ===")
close(_log_io)
