"""
Unified compute pipeline — all 7 stages in one Julia process.

Usage:  julia --project --threads=auto compute.jl            full run (hours)
        SMOKE=1 julia --project --threads=auto compute.jl    short check of every stage

A full run first moves the existing results and log to data/old/<time>/. A smoke run
uses tiny settings and writes to data/smoke/, so it leaves the results alone; its
numbers mean nothing. Figures are made separately by plot.jl.

Stages:
  1. Deterministic ODE analysis (Lyapunov spectrum, correlation dimension)
  2. SDE ensemble analysis (divergence, recurrence, phase-plane push)
  3. Bayesian DA — deterministic truth + SDE truth
  4. Event-based Bayesian forecasting
  5. Bifurcation diagram (κ′ sweep)
  6. Predictability horizon (entropy push-forward)
  7. Observation interval sensitivity

Outputs: data/*.jld2, data/compute_log.txt
"""

using DifferentialEquations, StochasticDiffEq
using Interpolations
using JLD2, Statistics, LinearAlgebra, Random, Dates
using ProgressMeter

include("src/SpringSlider.jl")
using .SpringSlider
include("params.jl")

const DATA_DIR = SMOKE ? joinpath(@__DIR__, "data", "smoke") : joinpath(@__DIR__, "data")
mkpath(DATA_DIR)

# Archive existing results before recomputing, one folder per run so nothing is overwritten
if !SMOKE
    old_dir = joinpath(DATA_DIR, "old", Dates.format(Dates.now(), "yyyy-mm-dd_HHMMSS"))
    mkpath(old_dir)
    for f in readdir(DATA_DIR; join=true)
        (endswith(f, ".jld2") || basename(f) == "compute_log.txt") && mv(f, joinpath(old_dir, basename(f)))
    end
    println("Moved existing results to $old_dir")
end

const _log_io = open(joinpath(DATA_DIR, "compute_log.txt"), "w")
tlog(args...) = (println(args...); println(_log_io, args...); flush(_log_io))

tlog("=== Spring-Slider Compute Pipeline ===\n")
tlog("Started: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))")
tlog("Threads: $(Threads.nthreads())\n")

try

# ─────────────────────────────────────────────────────────────────────────────
# Stage 1: Deterministic ODE analysis
# ─────────────────────────────────────────────────────────────────────────────
tlog("[1/7] Deterministic Analysis")

p = make_params()
tlog("  Parameters: β₁=$(p.β₁), β₂=$(p.β₂), ρ=$(p.ρ), κ=$(round(p.κ, digits=6)), v₀=$(p.v₀)")

sol = solve(ODEProblem(ode!, u0, (0.0, T_END), p),
    Vern9(); abstol=ABSTOL_TRAJ, reltol=RELTOL_TRAJ, saveat=DT_SAVE)
idx_post = findfirst(sol.t .>= T_TRANSIENT)
t_det = sol.t[idx_post:end]
x_det = Array(sol)[:, idx_post:end]
tlog("  Post-transient trajectory: $(length(t_det)) steps")

tlog("  Computing Lyapunov spectrum...")
λ, λ_history = lyapunov_spectrum(p;
    tspan=(0.0, T_END), u0=u0, dt_reortho=DT_REORTHO, transient=T_TRANSIENT,
    abstol=ABSTOL_TRAJ, reltol=RELTOL_TRAJ)
λ_sorted = sort(λ; rev=true)
D_KY = kaplan_yorke_dim(λ_sorted)
tlog("  λ = $(round.(λ_sorted, digits=5)),  sum = $(round(sum(λ_sorted), digits=6))")
tlog("  D_KY = $(round(D_KY, digits=4)),  τ_L = $(round(1/λ_sorted[1], digits=3))")

tlog("  Computing correlation dimension...")
traj = x_det'
T_theiler       = theiler_window(x_det[1, :])
T_theiler_efold = theiler_window_efold(x_det[1, :])
tlog("  Theiler window: zero-crossing=$T_theiler samples, 1/e crossing=$T_theiler_efold samples")
rng_idx = 1:100:size(x_det, 2)
dists_sample = [norm(x_det[:, i] - x_det[:, j]) for i in rng_idx, j in rng_idx if i != j]
d_max = maximum(dists_sample)
# Upper ε extended to d_max so the C(ε)→1 plateau is visible in the log-log plot
ε_vals = exp10.(range(log10(d_max * 0.001), log10(d_max * 1.0), length=40))

# Theiler sweep: multiples of T_efold up to 1 Lyapunov time
τ_L_samples = round(Int, 1 / λ_sorted[1] / DT_SAVE)
efold_mults = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0]
theiler_sweep_vals = round.(Int, efold_mults .* T_theiler_efold)
theiler_sweep_vals = sort(unique(vcat(theiler_sweep_vals, τ_L_samples)))
theiler_sweep_vals = filter(x -> x <= τ_L_samples, theiler_sweep_vals)
tlog("  Theiler sweep: $(theiler_sweep_vals) samples  (τ_L=$τ_L_samples samples)")

# Single O(n²) pass for all theiler values: no-Theiler, production Theiler, and sweep.
# Replaces 2 separate full-data correlation_dimension calls + theiler_sweep at n=5000.
n_full = size(traj, 1)
all_theiler_vals = sort(unique(vcat([0, T_theiler], theiler_sweep_vals)))
tlog("  Running correlation_dimension_multi (n=$n_full, $(length(all_theiler_vals)) Theiler values)...")
t0_multi = time()
d2_multi, logC_multi, logε_multi, sr_multi, ls_multi =
    correlation_dimension_multi(traj, ε_vals, all_theiler_vals; n_subsample=n_full)
t_multi = time() - t0_multi
tlog("  correlation_dimension_multi: $(round(t_multi, digits=1))s")

# Extract main curves by Theiler value (logε_multi is per-theiler, so each logε matches its logC)
idx_no = findfirst(==(0),         all_theiler_vals)
idx_tw = findfirst(==(T_theiler), all_theiler_vals)
d₂_no,         d₂_tw         = d2_multi[idx_no],  d2_multi[idx_tw]
logC_no,        logC_tw       = logC_multi[idx_no], logC_multi[idx_tw]
logε_no,        logε_tw       = logε_multi[idx_no], logε_multi[idx_tw]
slope_region_no, slope_region_tw = sr_multi[idx_no],  sr_multi[idx_tw]
local_slope_no,  local_slope_tw  = ls_multi[idx_no],  ls_multi[idx_tw]
tlog("  d₂ (full-data) = $(round(d₂_tw, digits=4)) (Theiler=$T_theiler), $(round(d₂_no, digits=4)) (no Theiler)")

# The sweep comes from the same full-data pass. A subsampled trajectory would not do:
# the window counts samples, so subsampling by a factor s widens it by s.
sweep_idx = [findfirst(==(T), all_theiler_vals) for T in theiler_sweep_vals]
d2_sweep, logε_sweep, logC_sweep = d2_multi[sweep_idx], logε_multi[sweep_idx], logC_multi[sweep_idx]
tlog("  Theiler sweep d₂: $(round.(d2_sweep, digits=4))")

# Fraction-based N convergence (small-N runs only; n_full result comes from multi pass above)
frac_vals = [0.01, 0.1, 0.2, 0.4, 0.5, 1.0]
n_subsample_vals = unique(round.(Int, frac_vals .* n_full))
# Note: this thins the trajectory rather than shortening it, so T_theiler spans more time at small N.
tlog("  Fraction-based d₂ convergence (n_full=$n_full)...")
d₂_by_N  = Float64[]
time_by_N = Float64[]
for N in filter(<(n_full), n_subsample_vals)
    t0 = time()
    d₂_N, _, _, _, _ = correlation_dimension(traj, ε_vals; theiler=T_theiler, n_subsample=N)
    push!(d₂_by_N, d₂_N)
    push!(time_by_N, time() - t0)
    tlog("    N=$N ($(round(N/n_full*100, digits=1))%): d₂=$(round(d₂_N, digits=4))  ($(round(time_by_N[end], digits=1))s)")
end
# Append n_full result (already computed in multi pass)
push!(d₂_by_N, d₂_tw)
push!(time_by_N, t_multi)
tlog("    N=$n_full (100.0%): d₂=$(round(d₂_tw, digits=4))  (from multi pass)")

jldsave(joinpath(DATA_DIR, "deterministic.jld2");
    t=t_det, x=x_det, λ=λ_sorted, λ_history, D_KY,
    d₂_tw, d₂_no, T_theiler, T_theiler_efold,
    logC_tw, logε_tw, logC_no, logε_no,
    slope_region_tw, slope_region_no,
    local_slope_tw, local_slope_no,
    d₂_by_N, n_subsample_vals, frac_vals, time_by_N,
    theiler_sweep_vals, theiler_sweep_stride=1, d2_sweep, logε_sweep, logC_sweep)
tlog("  Saved deterministic.jld2")

# ─────────────────────────────────────────────────────────────────────────────
# Stage 2: SDE ensemble analysis
# ─────────────────────────────────────────────────────────────────────────────
tlog("\n[2/7] SDE Ensemble Analysis")

u0_sde = x_det[:, 1]

t_sde = collect(range(T_SDE_START, T_SDE_END; step=DT_SAVE))
N_T_SDE = length(t_sde)

function run_sde_ensemble(diffusion_fn!, label, seed_base; σ_vals=SDE_SIGMA_VALS)
    tlog("  Running $label ensembles (t ∈ [$T_SDE_START, $T_SDE_END], N=$N_ENSEMBLE)...")
    ens_x1 = Vector{Matrix{Float64}}(undef, length(σ_vals))
    ivls_all = Vector{Vector{Float64}}(undef, length(σ_vals))
    for (iσ, σ) in enumerate(σ_vals)
        p_sde = make_params(; σ, ν=ν_RAD)
        x1_mat = fill(NaN, N_T_SDE, N_ENSEMBLE)
        prog_sde = Progress(N_ENSEMBLE, 1, "  $label σ = $σ ... ")
        Threads.@threads for itraj in 1:N_ENSEMBLE
            rng_sde = Random.MersenneTwister(seed_base * iσ + itraj)
            prob = SDEProblem(ode!, diffusion_fn!, u0_sde, (T_SDE_START, T_SDE_END), p_sde)
            sol_e = solve(prob, EulerHeun(); dt=DT_SDE_FINE, saveat=DT_SAVE, verbose=false, rng=rng_sde)
            n = min(length(sol_e.t), N_T_SDE)
            x1_mat[1:n, itraj] = sol_e[1, 1:n]
            next!(prog_sde)
        end
        ens_x1[iσ] = x1_mat
        ivls = Float64[]
        for itraj in 1:N_ENSEMBLE
            local_t_last = NaN
            for i in 2:N_T_SDE
                isnan(x1_mat[i, itraj]) && break
                if x1_mat[i-1, itraj] < X1_SLIP_THRESHOLD && x1_mat[i, itraj] >= X1_SLIP_THRESHOLD
                    !isnan(local_t_last) && push!(ivls, t_sde[i] - local_t_last)
                    local_t_last = t_sde[i]
                end
            end
        end
        ivls_all[iσ] = ivls
    end
    return ens_x1, ivls_all
end

ensemble_x1, intervals_sde = run_sde_ensemble(sde_diffusion!, "SDE(x₁)", RNG_SEED_SDE_ANALYSIS_BASE)
σ_VALS_X23 = SDE_SIGMA_VALS .* (σ_SDE_X23 / σ_SDE)
ensemble_x1_x23, intervals_sde_x23 = run_sde_ensemble(sde_diffusion_x23!, "SDE(x₂x₃)", RNG_SEED_SDE_ANALYSIS_BASE + 50_000; σ_vals=σ_VALS_X23)

intervals_det = Float64[]
let local_t_last = NaN
    for i in 2:length(t_det)
        if x_det[1, i-1] < X1_SLIP_THRESHOLD && x_det[1, i] >= X1_SLIP_THRESHOLD
            !isnan(local_t_last) && push!(intervals_det, t_det[i] - local_t_last)
            local_t_last = t_det[i]
        end
    end
end
tlog("  Deterministic: $(length(intervals_det)) intervals between events, mean interval = $(round(mean(intervals_det), digits=2))")

for (label, ens, σ_vals_ens) in [("SDE(x₁)", ensemble_x1, SDE_SIGMA_VALS), ("SDE(x₂x₃)", ensemble_x1_x23, σ_VALS_X23)]
    parts = join(["σ=$(σ_vals_ens[iσ]): σ̄(x₁)=$(round(mean(filter(!isnan, std(ens[iσ], dims=2))), digits=3))" for iσ in eachindex(σ_vals_ens)], ",  ")
    tlog("  $label spread — $parts")
end

tlog("  Generating 3D divergence trajectories...")
tspan_div = (T_SDE_START, T_SDE_START + 100.0)
p_div = make_params(; σ=σ_SDE, ν=ν_RAD)
idx_start_det = findfirst(t_det .>= T_SDE_START)
idx_end_det = findfirst(t_det .>= T_SDE_START + 100.0)
det_traj_3d = x_det[:, idx_start_det:idx_end_det]

trajs_3d = []
for i in 1:3
    rng_div = Random.MersenneTwister(RNG_SEED_SDE_DIVERGENCE_BASE + i)
    prob_div = SDEProblem(ode!, sde_diffusion!, u0_sde, tspan_div, p_div)
    sol_div = solve(prob_div, EulerHeun(); dt=DT_SDE_FINE, saveat=0.1, verbose=false, rng=rng_div)
    push!(trajs_3d, Array(sol_div))
end

p_div_x23 = make_params(; σ=σ_SDE_X23, ν=ν_RAD)
trajs_3d_x23 = []
for i in 1:3
    rng_div = Random.MersenneTwister(RNG_SEED_SDE_DIVERGENCE_BASE + 1000 + i)
    prob_div = SDEProblem(ode!, sde_diffusion_x23!, u0_sde, tspan_div, p_div_x23)
    sol_div = solve(prob_div, EulerHeun(); dt=DT_SDE_FINE, saveat=0.1, verbose=false, rng=rng_div)
    push!(trajs_3d_x23, Array(sol_div))
end

p_push = make_params(; σ=σ_SDE, ν=ν_RAD)
tspan_push = (T_SDE_START, T_SDE_START + maximum(PUSH_SNAPSHOT_OFFSETS))
n_save_push = length(PUSH_SNAPSHOT_OFFSETS)

function run_push_clouds(diffusion_fn!, label, seed_base, p_params)
    tlog("  Phase-plane push ($label)...")
    clouds = zeros(3, n_save_push, N_PUSH_CLOUD)
    prog = Progress(N_PUSH_CLOUD, 1, "  Pushing clouds ($label): ")
    Threads.@threads for itraj in 1:N_PUSH_CLOUD
        rng_push = Random.MersenneTwister(seed_base + itraj)
        prob_push = SDEProblem(ode!, diffusion_fn!, u0_sde, tspan_push, p_params)
        sol_push = solve(prob_push, EulerHeun();
            dt=DT_SDE_FINE, saveat=T_SDE_START .+ PUSH_SNAPSHOT_OFFSETS,
            save_start=false, verbose=false, rng=rng_push)
        n = min(size(sol_push, 2), n_save_push)
        clouds[:, 1:n, itraj] = Array(sol_push)[:, 1:n]
        next!(prog)
    end
    return [clouds[:, i, :] for i in 1:n_save_push]
end

p_push_x23 = make_params(; σ=σ_SDE_X23, ν=ν_RAD)
snapshot_clouds = run_push_clouds(sde_diffusion!, "x₁", RNG_SEED_SDE_PUSH_BASE, p_push)
snapshot_clouds_x23 = run_push_clouds(sde_diffusion_x23!, "x₂x₃", RNG_SEED_SDE_PUSH_BASE + 50_000, p_push_x23)

jldsave(joinpath(DATA_DIR, "sde_ensembles.jld2");
    t_sde, σ_vals=SDE_SIGMA_VALS, ensemble_x1,
    intervals_det, intervals_sde, u0_sde,
    trajs_3d, det_traj_3d,
    snapshot_clouds, PUSH_SNAPSHOT_OFFSETS,
    ensemble_x1_x23, intervals_sde_x23,
    trajs_3d_x23, snapshot_clouds_x23)
tlog("  Saved sde_ensembles.jld2")

# ─────────────────────────────────────────────────────────────────────────────
# Stage 3: Bayesian DA — deterministic truth + SDE truth
# ─────────────────────────────────────────────────────────────────────────────
tlog("\n[3/7] Bayesian Data Assimilation")

p = make_params()
dt_det = t_det[2] - t_det[1]

stride_bayes = round(Int, DT_OBS_BAYES / dt_det)

slip_search = findfirst(x_det[1, WARMUP_IDX:end] .>= X1_SLIP_THRESHOLD)
T_START_IDX = if !isnothing(slip_search)
    max(1, slip_search + WARMUP_IDX - 1 - 3 * stride_bayes)
else
    500
end

obs_indices = T_START_IDX .+ stride_bayes .* (0:N_OBS_BAYES)
t_obs_bayes = t_det[obs_indices[2:end]]
t_start_bayes = t_det[obs_indices[1]]
tlog("  Observation window: t ∈ [$(round(t_start_bayes, digits=1)), $(round(t_obs_bayes[end], digits=1))]")

x1_nodes_b, x2_nodes_b, x3_nodes_b, _ = make_grid(x_det'; n_per_axis=N_GRID, margin=GRID_MARGIN)
tlog("  Grid: $(N_GRID)³ = $(N_GRID^3) points")

det_window_idx = obs_indices[1]:obs_indices[end]
det_window_t = t_det[det_window_idx]
det_window_x1 = x_det[1, det_window_idx]

tlog("\n  ── Deterministic truth ──")
x_true_det = x_det[:, obs_indices[2:end]]
μ₀_det = x_det[:, obs_indices[1]]
rng_det = Random.MersenneTwister(RNG_SEED_BAYES_DET)
y_obs_det = x_true_det[1, :] .+ σ_OBS .* randn(rng_det, N_OBS_BAYES)

r_det = run_assimilation(t_obs_bayes, y_obs_det, x_true_det, t_start_bayes,
    x1_nodes_b, x2_nodes_b, x3_nodes_b, p;
    DT_OBS=DT_OBS_BAYES, σ_obs=σ_OBS, n_substeps=N_SUBSTEPS, σ_prior=σ_PRIOR, log_fn=tlog)

jldsave(joinpath(DATA_DIR, "bayes_det.jld2");
    t_obs=t_obs_bayes, y_obs=y_obs_det, x_true_obs=x_true_det, μ₀=μ₀_det,
    x1_nodes=collect(x1_nodes_b), x2_nodes=collect(x2_nodes_b), x3_nodes=collect(x3_nodes_b),
    prior_marg_hist=r_det.prior_marg_hist, post_marg_hist=r_det.post_marg_hist,
    prior_mean_hist=r_det.prior_mean_hist, prior_var_hist=r_det.prior_var_hist,
    post_mean_hist=r_det.post_mean_hist, post_var_hist=r_det.post_var_hist,
    skill_det=r_det.skill, skill_smooth_det=r_det.skill_smooth, kl_hist=r_det.kl_hist,
    z_scores_det=r_det.z_scores, z_scores_prior_det=r_det.z_scores_prior,
    z_scores_smooth_det=r_det.z_scores_smooth,
    z_scores_smooth_unc_det=r_det.z_scores_smooth_unc,
    skill_smooth_unc_det=r_det.skill_smooth_unc,
    marg_prior0=r_det.marg_prior0, marg_reana=r_det.marg_reana,
    t_prior_dense=r_det.t_prior_dense, prior_marg_dense=r_det.prior_marg_dense,
    t_post_dense=r_det.t_post_dense, post_marg_dense=r_det.post_marg_dense,
    post_marg_x2_dense=r_det.post_marg_x2_dense, post_marg_x3_dense=r_det.post_marg_x3_dense,
    smoother_marginals=r_det.smoother_marginals,
    smoother_marg_x2=r_det.smoother_marg_x2, smoother_marg_x3=r_det.smoother_marg_x3,
    smoother_marginals_unc=r_det.smoother_marginals_unc,
    det_window_t, det_window_x1)
tlog("  Saved bayes_det.jld2  (mean skill = $(round(mean(r_det.skill), digits=3)))")

tlog("\n  ── SDE truth (noise on x₁) ──")
p_sde_bayes = make_params(; σ=σ_SDE, ν=ν_RAD)
u0_sde_bayes = x_det[:, T_START_IDX]
t_end_sde_bayes = t_start_bayes + (N_OBS_BAYES + 1) * DT_OBS_BAYES + 1.0

rng_sde_bayes = Random.MersenneTwister(RNG_SEED_BAYES_SDE)
prob_sde_bayes = SDEProblem(ode!, sde_diffusion!, u0_sde_bayes,
    (t_start_bayes, t_end_sde_bayes), p_sde_bayes)
sol_sde_bayes = solve(prob_sde_bayes, EulerHeun();
    dt=DT_SDE_BAYES, saveat=DT_OBS_BAYES / 10, verbose=false,
    rng=Random.MersenneTwister(RNG_SEED_BAYES_SDE + RNG_TRUTH_OFFSET))

x_sde_at_obs = Matrix{Float64}(undef, 3, N_OBS_BAYES)
for (n, t_n) in enumerate(t_obs_bayes)
    idx = argmin(abs.(sol_sde_bayes.t .- t_n))
    x_sde_at_obs[:, n] = sol_sde_bayes.u[idx]
end
y_obs_sde_bayes = x_sde_at_obs[1, :] .+ σ_OBS .* randn(rng_sde_bayes, N_OBS_BAYES)

r_sde = run_assimilation(t_obs_bayes, y_obs_sde_bayes, x_sde_at_obs, t_start_bayes,
    x1_nodes_b, x2_nodes_b, x3_nodes_b, p;
    DT_OBS=DT_OBS_BAYES, σ_obs=σ_OBS, n_substeps=N_SUBSTEPS, σ_prior=σ_PRIOR, log_fn=tlog)

t_sde_dense = filter(t_ -> t_ >= t_start_bayes && t_ <= t_start_bayes + N_OBS_BAYES * DT_OBS_BAYES + 0.1, sol_sde_bayes.t)
x1_sde_dense = [sol_sde_bayes(t_)[1] for t_ in t_sde_dense]

jldsave(joinpath(DATA_DIR, "bayes_sde.jld2");
    t_obs_abs=t_obs_bayes, y_obs_sde=y_obs_sde_bayes,
    x_sde_at_obs, x_sde_initial=u0_sde_bayes, σ_SDE,
    x1_nodes=collect(x1_nodes_b), x2_nodes=collect(x2_nodes_b), x3_nodes=collect(x3_nodes_b),
    prior_marg_hist=r_sde.prior_marg_hist, post_marg_hist=r_sde.post_marg_hist,
    prior_mean_hist=r_sde.prior_mean_hist, prior_var_hist=r_sde.prior_var_hist,
    post_mean_hist=r_sde.post_mean_hist, post_var_hist=r_sde.post_var_hist,
    skill_sde=r_sde.skill, skill_smooth_sde=r_sde.skill_smooth, kl_hist=r_sde.kl_hist,
    marg_prior0=r_sde.marg_prior0, marg_reana=r_sde.marg_reana,
    z_scores_sde=r_sde.z_scores, z_scores_prior_sde=r_sde.z_scores_prior,
    z_scores_smooth_sde=r_sde.z_scores_smooth,
    z_scores_smooth_unc_sde=r_sde.z_scores_smooth_unc,
    skill_smooth_unc_sde=r_sde.skill_smooth_unc,
    t_prior_dense=r_sde.t_prior_dense, prior_marg_dense=r_sde.prior_marg_dense,
    t_post_dense=r_sde.t_post_dense, post_marg_dense=r_sde.post_marg_dense,
    post_marg_x2_dense=r_sde.post_marg_x2_dense, post_marg_x3_dense=r_sde.post_marg_x3_dense,
    smoother_marginals=r_sde.smoother_marginals,
    smoother_marg_x2=r_sde.smoother_marg_x2, smoother_marg_x3=r_sde.smoother_marg_x3,
    smoother_marginals_unc=r_sde.smoother_marginals_unc,
    t_sde_dense, x1_sde_dense,
    det_window_t, det_window_x1)
tlog("  Saved bayes_sde.jld2  (mean skill = $(round(mean(r_sde.skill), digits=3)))")

tlog("\n  ── SDE truth (noise on x₂, x₃) ──")
p_sde_x23_bayes = make_params(; σ=σ_SDE_X23, ν=ν_RAD)
u0_sde_x23_bayes = x_det[:, T_START_IDX]
t_end_sde_x23_bayes = t_start_bayes + (N_OBS_BAYES + 1) * DT_OBS_BAYES + 1.0

rng_sde_x23_bayes = Random.MersenneTwister(RNG_SEED_BAYES_SDE_X23)
prob_sde_x23_bayes = SDEProblem(ode!, sde_diffusion_x23!, u0_sde_x23_bayes,
    (t_start_bayes, t_end_sde_x23_bayes), p_sde_x23_bayes)
sol_sde_x23_bayes = solve(prob_sde_x23_bayes, EulerHeun();
    dt=DT_SDE_BAYES, saveat=DT_OBS_BAYES / 10, verbose=false,
    rng=Random.MersenneTwister(RNG_SEED_BAYES_SDE_X23 + RNG_TRUTH_OFFSET))

x_sde_x23_at_obs = Matrix{Float64}(undef, 3, N_OBS_BAYES)
for (n, t_n) in enumerate(t_obs_bayes)
    idx = argmin(abs.(sol_sde_x23_bayes.t .- t_n))
    x_sde_x23_at_obs[:, n] = sol_sde_x23_bayes.u[idx]
end
y_obs_sde_x23_bayes = x_sde_x23_at_obs[1, :] .+ σ_OBS .* randn(rng_sde_x23_bayes, N_OBS_BAYES)

r_sde_x23 = run_assimilation(t_obs_bayes, y_obs_sde_x23_bayes, x_sde_x23_at_obs, t_start_bayes,
    x1_nodes_b, x2_nodes_b, x3_nodes_b, p;
    DT_OBS=DT_OBS_BAYES, σ_obs=σ_OBS, n_substeps=N_SUBSTEPS, σ_prior=σ_PRIOR, log_fn=tlog)

t_sde_x23_dense = filter(t_ -> t_ >= t_start_bayes && t_ <= t_start_bayes + N_OBS_BAYES * DT_OBS_BAYES + 0.1, sol_sde_x23_bayes.t)
x1_sde_x23_dense = [sol_sde_x23_bayes(t_)[1] for t_ in t_sde_x23_dense]

jldsave(joinpath(DATA_DIR, "bayes_sde_x23.jld2");
    t_obs_abs=t_obs_bayes, y_obs_sde=y_obs_sde_x23_bayes,
    x_sde_at_obs=x_sde_x23_at_obs, x_sde_initial=u0_sde_x23_bayes, σ_SDE,
    x1_nodes=collect(x1_nodes_b), x2_nodes=collect(x2_nodes_b), x3_nodes=collect(x3_nodes_b),
    prior_marg_hist=r_sde_x23.prior_marg_hist, post_marg_hist=r_sde_x23.post_marg_hist,
    prior_mean_hist=r_sde_x23.prior_mean_hist, prior_var_hist=r_sde_x23.prior_var_hist,
    post_mean_hist=r_sde_x23.post_mean_hist, post_var_hist=r_sde_x23.post_var_hist,
    skill_sde=r_sde_x23.skill, skill_smooth_sde=r_sde_x23.skill_smooth, kl_hist=r_sde_x23.kl_hist,
    marg_prior0=r_sde_x23.marg_prior0, marg_reana=r_sde_x23.marg_reana,
    z_scores_sde=r_sde_x23.z_scores, z_scores_prior_sde=r_sde_x23.z_scores_prior,
    z_scores_smooth_sde=r_sde_x23.z_scores_smooth,
    z_scores_smooth_unc_sde=r_sde_x23.z_scores_smooth_unc,
    skill_smooth_unc_sde=r_sde_x23.skill_smooth_unc,
    t_prior_dense=r_sde_x23.t_prior_dense, prior_marg_dense=r_sde_x23.prior_marg_dense,
    t_post_dense=r_sde_x23.t_post_dense, post_marg_dense=r_sde_x23.post_marg_dense,
    post_marg_x2_dense=r_sde_x23.post_marg_x2_dense, post_marg_x3_dense=r_sde_x23.post_marg_x3_dense,
    smoother_marginals=r_sde_x23.smoother_marginals,
    smoother_marg_x2=r_sde_x23.smoother_marg_x2, smoother_marg_x3=r_sde_x23.smoother_marg_x3,
    smoother_marginals_unc=r_sde_x23.smoother_marginals_unc,
    t_sde_dense=t_sde_x23_dense, x1_sde_dense=x1_sde_x23_dense,
    det_window_t, det_window_x1)
tlog("  Saved bayes_sde_x23.jld2  (mean skill = $(round(mean(r_sde_x23.skill), digits=3)))")
tlog("  Mean skill — det: $(round(mean(r_det.skill), digits=3)),  SDE(x₁): $(round(mean(r_sde.skill), digits=3)),  SDE(x₂x₃): $(round(mean(r_sde_x23.skill), digits=3))")
tlog("  Filter z-score std:")
for (label, r) in [("det", r_det), ("SDE(x₁)", r_sde), ("SDE(x₂x₃)", r_sde_x23)]
    tlog("    $label: $(round(std(r.z_scores), digits=3))")
end
tlog("  Smoother z-score std (capped/uncapped):")
for (label, r) in [("det", r_det), ("SDE(x₁)", r_sde), ("SDE(x₂x₃)", r_sde_x23)]
    std_cap = std(r.z_scores_smooth)
    std_unc = std(r.z_scores_smooth_unc)
    tlog("    $label: capped=$(round(std_cap,digits=3))  uncapped=$(round(std_unc,digits=3))")
end

# ─────────────────────────────────────────────────────────────────────────────
# Stage 4: Event-based Bayesian forecasting
# ─────────────────────────────────────────────────────────────────────────────
tlog("\n[4/7] Event Forecasting")

p_det_fc = make_params()
dt_det = t_det[2] - t_det[1]
τ_L = 1 / λ_sorted[1]

tlog("  Detecting stick-slip events...")
event_peak_indices = let
    peaks = Int[]
    in_ev = false
    for i in (WARMUP_IDX+1):length(t_det)-1
        if !in_ev && x_det[1, i-1] < X1_SLIP_THRESHOLD && x_det[1, i] >= X1_SLIP_THRESHOLD
            window_end = min(i + 50, length(t_det))
            peak_offset = argmax(x_det[1, i:window_end]) - 1
            push!(peaks, i + peak_offset)
            in_ev = true
        elseif in_ev && x_det[1, i] < X1_SLIP_THRESHOLD
            in_ev = false
        end
    end
    peaks
end

if length(event_peak_indices) < N_EVENTS + N_FORECAST
    error("Not enough events: found $(length(event_peak_indices)), need $(N_EVENTS + N_FORECAST)")
end

min_start_idx = WARMUP_IDX + round(Int, (N_OBS_PER_EVENT ÷ 2) * DT_BURST / dt_det) + 10
first_usable = findfirst(idx -> idx > min_start_idx, event_peak_indices)
isnothing(first_usable) && error("No events after the warm-up window")
event_peak_indices = event_peak_indices[first_usable:first_usable+N_EVENTS+N_FORECAST-1]

event_times = t_det[event_peak_indices[1:N_EVENTS]]
future_event_times = t_det[event_peak_indices[N_EVENTS+1:end]]
tlog("  Assimilation events: $(N_EVENTS),  forecast events: $(N_FORECAST)")

t_assim_start = event_times[1] - DT_BURST
t_assim_end = event_times[end] + 15.0
t_obs_all = collect(t_assim_start:DT_OBS_REGULAR:t_assim_end)
n_obs_total = length(t_obs_all)
tlog("  Total observations: $n_obs_total (Δt = $DT_OBS_REGULAR)")

traj_full_fc = x_det'
x1n_fc, x2n_fc, x3n_fc, _ = make_grid(traj_full_fc; n_per_axis=N_GRID, margin=GRID_MARGIN)
x1f_fc, x2f_fc, x3f_fc = x1n_fc, x2n_fc, x3n_fc   # the forecast stays on the assimilation grid

σ_climate = std(x_det[1, WARMUP_IDX:end])
lyapunov_time = τ_L
tlog("  σ_climate = $(round(σ_climate, digits=4)),  τ_L = $(round(lyapunov_time, digits=3))")

results_fc = Dict{String,Any}()

# Every prediction step has one of a few lengths, so each flow map is solved once.
bounds_fc = (x1n_fc[1], x1n_fc[end], x2n_fc[1], x2n_fc[end], x3n_fc[1], x3n_fc[end])
flow_maps_fc = Dict{Float64,FlowMap}()
flow_map_fc(dt) = get!(flow_maps_fc, round(dt; digits=9)) do
    build_flow_map(x1n_fc, x2n_fc, x3n_fc, p_det_fc, dt; abstol=ABSTOL_DA, reltol=RELTOL_DA)
end

for (case_name, truth_mode) in [("ODE", :det), ("SDE", :sde), ("SDE_x23", :sde_x23)]
    tlog("\n  ── Case: $case_name truth ──")

    t_start_sim = t_obs_all[1] - DT_BURST
    T_forecast_end = future_event_times[end] + 5.0

    if truth_mode == :det
        x_true_at_time = t -> x_det[:, nearest_idx(t_det, t)]
        x1_true_at_time = t -> x_det[1, nearest_idx(t_det, t)]
    elseif truth_mode == :sde
        p_sde_fc = make_params(; σ=σ_SDE, ν=ν_RAD)
        u0_sde_fc = x_det[:, nearest_idx(t_det, t_start_sim)]
        rng_sde_fc = Random.MersenneTwister(RNG_SEED_EVENT_FC)
        prob_sde_fc = SDEProblem(ode!, sde_diffusion!, u0_sde_fc,
            (t_start_sim, T_forecast_end + 5.0), p_sde_fc)
        sol_sde_fc = solve(prob_sde_fc, EulerHeun(); dt=DT_SDE_BAYES,
            saveat=DT_SAVE, verbose=false, rng=rng_sde_fc)
        tlog("    SDE solved: $(length(sol_sde_fc.t)) steps")
        t_sde_fc = sol_sde_fc.t
        x_sde_fc = hcat(sol_sde_fc.u...)
        x_true_at_time = t -> x_sde_fc[:, nearest_idx(t_sde_fc, t)]
        x1_true_at_time = t -> x_sde_fc[1, nearest_idx(t_sde_fc, t)]
    else  # :sde_x23
        p_sde_x23_fc = make_params(; σ=σ_SDE_X23, ν=ν_RAD)
        u0_sde_x23_fc = x_det[:, nearest_idx(t_det, t_start_sim)]
        rng_sde_x23_fc = Random.MersenneTwister(RNG_SEED_BAYES_SDE_X23)
        prob_sde_x23_fc = SDEProblem(ode!, sde_diffusion_x23!, u0_sde_x23_fc,
            (t_start_sim, T_forecast_end + 5.0), p_sde_x23_fc)
        sol_sde_x23_fc = solve(prob_sde_x23_fc, EulerHeun(); dt=DT_SDE_BAYES,
            saveat=DT_SAVE, verbose=false, rng=rng_sde_x23_fc)
        tlog("    SDE(x₂x₃) solved: $(length(sol_sde_x23_fc.t)) steps")
        t_sde_fc = sol_sde_x23_fc.t
        x_sde_fc = hcat(sol_sde_x23_fc.u...)
        x_true_at_time = t -> x_sde_fc[:, nearest_idx(t_sde_fc, t)]
        x1_true_at_time = t -> x_sde_fc[1, nearest_idx(t_sde_fc, t)]
    end

    _t_hi = truth_mode == :det ? t_det : t_sde_fc
    _x1_hi = truth_mode == :det ? x_det[1, :] : x_sde_fc[1, :]
    _mask_hi = (_t_hi .>= t_obs_all[1] - DT_BURST) .& (_t_hi .<= T_forecast_end)
    t_true_hires = _t_hi[_mask_hi]
    x1_true_hires = _x1_hi[_mask_hi]

    rng_obs_fc = Random.MersenneTwister(RNG_SEED_EVENT_OBS + (truth_mode == :sde ? 1 : truth_mode == :sde_x23 ? 2 : 0))
    x_true_obs_all = hcat([x_true_at_time(t) for t in t_obs_all]...)
    y_obs_all = x_true_obs_all[1, :] .+ σ_OBS .* randn(rng_obs_fc, n_obs_total)

    p_prior0_fc = gaussian_prior(x1n_fc, x2n_fc, x3n_fc, [0.0, 0.0, 0.0], σ_PRIOR)

    tlog("    Assimilation phase ($n_obs_total obs)...")
    t_assim_dense = Float64[]
    mean_x1_assim_dense = Float64[]
    std_x1_assim_dense = Float64[]
    x1_true_assim_dense = Float64[]
    p_event_assim = Float64[]
    marg_x1_assim_dense = Vector{Vector{Float64}}()
    step_mass_assim = Float64[]

    p_current_fc = copy(p_prior0_fc)
    p_pred_fc = similar(p_current_fc)
    p_post_fc = similar(p_current_fc)
    p_sub_fc = similar(p_current_fc)

    t_prev_fc = t_obs_all[1] - DT_BURST

    prog_assim_fc = Progress(n_obs_total, 1, "    Assimilating: ")
    for n in 1:n_obs_total
        t_n = t_obs_all[n]
        Δt = t_n - t_prev_fc
        nsub = max(1, ceil(Int, Δt / DT_SUB_MAX))
        dt_sub = Δt / nsub

        copy!(p_sub_fc, p_current_fc)
        step_mass = Inf
        for s in 1:nsub
            mass = transport!(p_pred_fc, p_sub_fc, flow_map_fc(dt_sub), x1n_fc, x2n_fc, x3n_fc)
            step_mass = min(step_mass, mass)
            t_sub = t_prev_fc + s * dt_sub
            μ_sub, σ²_sub = posterior_mean_var(p_pred_fc, x1n_fc, x2n_fc, x3n_fc)
            push!(t_assim_dense, t_sub)
            push!(mean_x1_assim_dense, μ_sub[1])
            push!(std_x1_assim_dense, sqrt(max(σ²_sub[1], 0.0)))
            push!(x1_true_assim_dense, x1_true_at_time(t_sub))
            push!(p_event_assim, event_probability(p_pred_fc, x1n_fc, x2n_fc, x3n_fc;
                threshold=X1_SLIP_THRESHOLD))
            push!(marg_x1_assim_dense, marginal_x1(p_pred_fc, x1n_fc, x2n_fc, x3n_fc))
            copy!(p_sub_fc, p_pred_fc)
        end

        # Judge collapse on the mass before normalisation; afterwards it is always 1.
        push!(step_mass_assim, step_mass)
        collapsed = step_mass < MIN_STEP_MASS
        if collapsed
            println(_log_io, "    WARNING: obs $n: only $(round(step_mass, sigdigits=2)) of the mass stayed on the grid, restarting from the prior")
            flush(_log_io)
            copy!(p_pred_fc, p_prior0_fc)
        end

        analysis_step!(p_post_fc, p_pred_fc, x1n_fc, x2n_fc, x3n_fc, y_obs_all[n], σ_OBS)

        μ_po, σ²_po = posterior_mean_var(p_post_fc, x1n_fc, x2n_fc, x3n_fc)
        mean_x1_assim_dense[end] = μ_po[1]
        std_x1_assim_dense[end] = sqrt(max(σ²_po[1], 0.0))
        p_event_assim[end] = event_probability(p_post_fc, x1n_fc, x2n_fc, x3n_fc;
            threshold=X1_SLIP_THRESHOLD)
        marg_x1_assim_dense[end] = marginal_x1(p_post_fc, x1n_fc, x2n_fc, x3n_fc)

        p_current_fc = copy(p_post_fc)
        t_prev_fc = t_n
        next!(prog_assim_fc; showvalues=[
            (:obs,     "$n/$n_obs_total"),
            (:μ_post,  round(μ_po[1], digits=3)),
            (:collapsed, collapsed),
        ])
    end
    n_off_grid = count(x -> !SpringSlider.in_grid_bounds(x[1], x[2], x[3], bounds_fc), eachcol(x_true_obs_all))
    tlog("    Assimilation complete. Truth off the grid at $n_off_grid of $n_obs_total observations; " *
         "$(count(<(MIN_STEP_MASS), step_mass_assim)) restarts.")

    let dt_dense = length(t_assim_dense) > 1 ?
                   (t_assim_dense[end] - t_assim_dense[1]) / (length(t_assim_dense) - 1) : DT_SUB_MAX
        N_win = max(1, ceil(Int, T_EVENT_WINDOW / dt_dense))
        p_event_assim .= [maximum(p_event_assim[n:min(end, n + N_win - 1)])
                          for n in eachindex(p_event_assim)]
    end

    p_fc = copy(p_current_fc)

    tlog("    Free forecast phase...")
    T_start_fc = t_obs_all[end]
    T_end_fc = future_event_times[end] + 5.0

    t_forecast = Float64[]
    p_event_forecast = Float64[]
    mean_x1_forecast = Float64[]
    std_x1_forecast = Float64[]
    x1_true_forecast = Float64[]
    marg_x1_forecast = Vector{Vector{Float64}}()

    p_fc_next = similar(p_fc)
    t_fc_current = T_start_fc
    n_steps_fc = ceil(Int, (T_end_fc - T_start_fc) / DT_FORECAST_SUB)
    prog_fc = Progress(n_steps_fc, 1, "    Forecasting: ")

    while t_fc_current < T_end_fc
        dt_step = min(DT_FORECAST_SUB, T_end_fc - t_fc_current)
        transport!(p_fc_next, p_fc, flow_map_fc(dt_step), x1f_fc, x2f_fc, x3f_fc)
        t_fc_current += dt_step
        next!(prog_fc)
        push!(t_forecast, t_fc_current)
        push!(p_event_forecast, event_probability(p_fc_next, x1f_fc, x2f_fc, x3f_fc;
            threshold=X1_SLIP_THRESHOLD))
        μ_fc, σ²_fc = posterior_mean_var(p_fc_next, x1f_fc, x2f_fc, x3f_fc)
        push!(mean_x1_forecast, μ_fc[1])
        push!(std_x1_forecast, sqrt(max(σ²_fc[1], 0.0)))
        push!(x1_true_forecast, x1_true_at_time(t_fc_current))
        push!(marg_x1_forecast, marginal_x1(p_fc_next, x1f_fc, x2f_fc, x3f_fc))
        copy!(p_fc, p_fc_next)
    end
    tlog("    Forecast complete: $(length(t_forecast)) steps.")

    if !isempty(p_event_forecast)
        N_win = max(1, ceil(Int, T_EVENT_WINDOW / DT_FORECAST_SUB))
        p_event_forecast = [maximum(p_event_forecast[i:min(end, i + N_win - 1)])
                            for i in eachindex(p_event_forecast)]
    end

    z_score = abs.(mean_x1_forecast .- x1_true_forecast) ./ max.(std_x1_forecast, 1e-6)
    event_cycle = length(event_times) > 1 ? median(diff(event_times)) : 80.0
    n_smooth = max(1, round(Int, (event_cycle / 4.0) / DT_FORECAST_SUB))
    smoothed_z = [mean(z_score[max(1, i - n_smooth ÷ 2):min(end, i + n_smooth ÷ 2)])
                  for i in eachindex(z_score)]
    skill_idx = findfirst(smoothed_z .>= 1.5)
    T_skill_horizon = if isnothing(skill_idx)
        tlog("    Skill never lost.")
        T_end_fc - T_start_fc
    else
        lead = t_forecast[skill_idx] - T_start_fc
        tlog("    Skill horizon: $(round(lead, digits=2)) t.u. ($(round(lead/lyapunov_time, digits=2)) τ_L)")
        lead
    end

    in_sigma = abs.(mean_x1_forecast .- x1_true_forecast) .<= std_x1_forecast
    cumulative_coverage = cumsum(in_sigma) ./ (1:length(in_sigma))
    cov_idx = findlast(cumulative_coverage .>= 0.68)
    T_coverage = if isnothing(cov_idx)
        tlog("    Coverage horizon: never reached 68%.")
        0.0
    else
        lead = t_forecast[cov_idx] - T_start_fc
        tlog("    Coverage horizon (68%): $(round(lead, digits=2)) t.u. ($(round(lead/lyapunov_time, digits=2)) τ_L)")
        lead
    end

    # Keep only the last 200 t.u. of assimilation marginals for plotting
    T_MARG_WINDOW = 200.0
    t_assim_end_tmp = isempty(t_assim_dense) ? 0.0 : t_assim_dense[end]
    marg_mask = t_assim_dense .>= (t_assim_end_tmp - T_MARG_WINDOW)
    t_marg_assim      = t_assim_dense[marg_mask]
    marg_x1_assim_out = marg_x1_assim_dense[marg_mask]

    results_fc[case_name] = (
        t_obs_all=t_obs_all, t_forecast=t_forecast,
        p_event_assimilation=p_event_assim, p_event_forecast=p_event_forecast,
        t_true_hires=t_true_hires, x1_true_hires=x1_true_hires,
        t_assim_dense=t_assim_dense,
        mean_x1_assim=mean_x1_assim_dense, std_x1_assim=std_x1_assim_dense,
        mean_x1_forecast=mean_x1_forecast, std_x1_forecast=std_x1_forecast,
        x1_true_assim=x1_true_assim_dense, x1_true_forecast=x1_true_forecast,
        x1f_nodes=collect(x1f_fc), marg_x1_forecast=marg_x1_forecast,
        t_marg_assim=t_marg_assim, marg_x1_assim=marg_x1_assim_out,
        x1n_nodes=collect(x1n_fc),
        T_skill_horizon=T_skill_horizon, T_coverage=T_coverage,
        y_obs_all=y_obs_all, x_true_obs_all=x_true_obs_all, step_mass_assim=step_mass_assim,
    )
end

ode_fc = results_fc["ODE"]
sde_fc = results_fc["SDE"]
sde_x23_fc = results_fc["SDE_x23"]

jldsave(joinpath(DATA_DIR, "event_forecast.jld2");
    event_times, future_event_times, t_obs_all,
    ode_y_obs=ode_fc.y_obs_all, sde_y_obs=sde_fc.y_obs_all, sde_x23_y_obs=sde_x23_fc.y_obs_all,
    ode_step_mass=ode_fc.step_mass_assim, sde_step_mass=sde_fc.step_mass_assim,
    sde_x23_step_mass=sde_x23_fc.step_mass_assim,
    σ_climate, lyapunov_time,
    x1_nodes=collect(x1n_fc), x2_nodes=collect(x2n_fc), x3_nodes=collect(x3n_fc),
    x1f_nodes=collect(x1f_fc), x2f_nodes=collect(x2f_fc), x3f_nodes=collect(x3f_fc),
    ode_t_assim_dense=ode_fc.t_assim_dense,
    ode_t_forecast=ode_fc.t_forecast,
    ode_p_event_assim=ode_fc.p_event_assimilation,
    ode_p_event_forecast=ode_fc.p_event_forecast,
    ode_mean_x1_assim=ode_fc.mean_x1_assim, ode_std_x1_assim=ode_fc.std_x1_assim,
    ode_mean_x1_forecast=ode_fc.mean_x1_forecast, ode_std_x1_forecast=ode_fc.std_x1_forecast,
    ode_x1_true_assim=ode_fc.x1_true_assim, ode_x1_true_forecast=ode_fc.x1_true_forecast,
    ode_marg_x1_forecast=ode_fc.marg_x1_forecast, ode_T_skill_horizon=ode_fc.T_skill_horizon,
    ode_T_coverage=ode_fc.T_coverage,
    ode_t_marg_assim=ode_fc.t_marg_assim, ode_marg_x1_assim=ode_fc.marg_x1_assim,
    ode_x1n_nodes=ode_fc.x1n_nodes,
    sde_t_assim_dense=sde_fc.t_assim_dense,
    sde_t_forecast=sde_fc.t_forecast,
    sde_p_event_assim=sde_fc.p_event_assimilation,
    sde_p_event_forecast=sde_fc.p_event_forecast,
    sde_mean_x1_assim=sde_fc.mean_x1_assim, sde_std_x1_assim=sde_fc.std_x1_assim,
    sde_mean_x1_forecast=sde_fc.mean_x1_forecast, sde_std_x1_forecast=sde_fc.std_x1_forecast,
    sde_x1_true_assim=sde_fc.x1_true_assim, sde_x1_true_forecast=sde_fc.x1_true_forecast,
    sde_marg_x1_forecast=sde_fc.marg_x1_forecast, sde_T_skill_horizon=sde_fc.T_skill_horizon,
    sde_T_coverage=sde_fc.T_coverage,
    sde_t_marg_assim=sde_fc.t_marg_assim, sde_marg_x1_assim=sde_fc.marg_x1_assim,
    sde_x23_t_assim_dense=sde_x23_fc.t_assim_dense,
    sde_x23_t_forecast=sde_x23_fc.t_forecast,
    sde_x23_p_event_assim=sde_x23_fc.p_event_assimilation,
    sde_x23_p_event_forecast=sde_x23_fc.p_event_forecast,
    sde_x23_mean_x1_assim=sde_x23_fc.mean_x1_assim, sde_x23_std_x1_assim=sde_x23_fc.std_x1_assim,
    sde_x23_mean_x1_forecast=sde_x23_fc.mean_x1_forecast, sde_x23_std_x1_forecast=sde_x23_fc.std_x1_forecast,
    sde_x23_x1_true_assim=sde_x23_fc.x1_true_assim, sde_x23_x1_true_forecast=sde_x23_fc.x1_true_forecast,
    sde_x23_marg_x1_forecast=sde_x23_fc.marg_x1_forecast, sde_x23_T_skill_horizon=sde_x23_fc.T_skill_horizon,
    sde_x23_T_coverage=sde_x23_fc.T_coverage,
    sde_x23_t_marg_assim=sde_x23_fc.t_marg_assim, sde_x23_marg_x1_assim=sde_x23_fc.marg_x1_assim)
tlog("  Saved event_forecast.jld2")

# ─────────────────────────────────────────────────────────────────────────────
# Stage 5: Bifurcation diagram
# ─────────────────────────────────────────────────────────────────────────────
tlog("\n[5/7] Bifurcation Diagram")

kappa_prime_vals = LinRange(KAPPA_LO, KAPPA_HI, N_KAPPA)
tlog("  κ′ sweep: $KAPPA_LO → $KAPPA_HI, N = $N_KAPPA")

maxima_by_kappa = Vector{Vector{Float64}}(undef, N_KAPPA)

prog_bif = Progress(N_KAPPA, 1, "  Bifurcation: ")
Threads.@threads for idx in 1:N_KAPPA
    κp = kappa_prime_vals[idx]
    p_bif = make_params(; κ_prime=κp)
    prob = ODEProblem(ode!, float.(u0), (0.0, T_BIF_END), p_bif)
    sol_bif = solve(prob, Vern9(); abstol=ABSTOL_DA, reltol=RELTOL_DA, saveat=DT_BIF_SAVE, verbose=false)
    post_idx = findfirst(sol_bif.t .>= T_BIF_TRANSIENT)
    # A failed solve is a trajectory that blew up in finite time: no bounded attractor.
    if isnothing(post_idx) || sol_bif.retcode != ReturnCode.Success
        maxima_by_kappa[idx] = Float64[]
    else
        x1_post = [u_bif[1] for u_bif in sol_bif.u[post_idx:end]]
        maxima_by_kappa[idx] = find_local_maxima(x1_post)
    end
    next!(prog_bif)
end
tlog("  Sweep complete. κ′ values with a bounded solution: $(count(m -> !isempty(m), maxima_by_kappa)) of $N_KAPPA")

jldsave(joinpath(DATA_DIR, "bifurcation.jld2");
    kappa_prime_vals=collect(kappa_prime_vals), maxima_by_kappa)
tlog("  Saved bifurcation.jld2")

# ─────────────────────────────────────────────────────────────────────────────
# Stage 6: Predictability horizon
# ─────────────────────────────────────────────────────────────────────────────
tlog("\n[6/7] Predictability Horizon")

p = make_params()
λ₁ = λ_sorted[1]
τ_L = 1 / λ₁
tlog("  λ₁ = $(round(λ₁, digits=6)),  τ_L = $(round(τ_L, digits=1))")

x1n_pr, x2n_pr, x3n_pr, _ = make_grid(x_det'; n_per_axis=N_GRID_COARSE, margin=GRID_MARGIN)
tlog("  Grid: $(N_GRID_COARSE)³ = $(N_GRID_COARSE^3) points")

H_climate = attractor_entropy(x_det, x1n_pr, x2n_pr, x3n_pr)
tlog("  H_∞ = $(round(H_climate, digits=4)) nats")

u0_idx_pred = round(Int, size(x_det, 2) * 0.25)
μ_init_pred = x_det[:, u0_idx_pred]
p_init_pred = gaussian_prior(x1n_pr, x2n_pr, x3n_pr, μ_init_pred, σ_INIT_PRED)
H0 = differential_entropy(p_init_pred, x1n_pr, x2n_pr, x3n_pr)
tlog("  H₀ = $(round(H0, digits=4)),  μ_init = $(round.(μ_init_pred, digits=4))")

T_MAX_PRED = 4.0 * τ_L
N_STEPS_PRED = round(Int, T_MAX_PRED / DT_STEP_PRED)
tlog("  Push-forward: DT=$DT_STEP_PRED, T_MAX=$(round(T_MAX_PRED, digits=1)), N=$N_STEPS_PRED")

t_vals_pred = Float64[0.0]
entropy_vals = Float64[H0]

p_current_pr = copy(p_init_pred)
p_next_pr = similar(p_current_pr)

fm_pred = build_flow_map(x1n_pr, x2n_pr, x3n_pr, p, DT_STEP_PRED; abstol=ABSTOL_FC, reltol=RELTOL_FC)
prog_pred = Progress(N_STEPS_PRED, 1, "  Push-forward: ")
for step_pr in 1:N_STEPS_PRED
    transport!(p_next_pr, p_current_pr, fm_pred, x1n_pr, x2n_pr, x3n_pr)
    H_t = differential_entropy(p_next_pr, x1n_pr, x2n_pr, x3n_pr)
    push!(t_vals_pred, step_pr * DT_STEP_PRED)
    push!(entropy_vals, H_t)
    copy!(p_current_pr, p_next_pr)
    next!(prog_pred; showvalues=[(:H, round(H_t, digits=4))])
end

H_threshold = H0 + (1 - 1 / exp(1)) * (H_climate - H0)
T_star_idx = findfirst(entropy_vals .>= H_threshold)
T_star = isnothing(T_star_idx) ? NaN : t_vals_pred[T_star_idx]
tlog("  T★ = $(round(T_star, digits=1)),  τ_L = $(round(τ_L, digits=1))")

n_fit = max(2, round(Int, 0.2 * N_STEPS_PRED))
slope_fit = (entropy_vals[n_fit+1] - entropy_vals[1]) / t_vals_pred[n_fit+1]
# Without interpolation, dH/dt would be the mean trace of ∂f/∂x, i.e. Σλ < 0. Growth is numerical.
tlog("  Measured dH/dt (early) = $(round(slope_fit, digits=6))  vs  Σλ = $(round(sum(λ_sorted), digits=6)) for exact transport")

jldsave(joinpath(DATA_DIR, "predictability.jld2");
    t_vals=t_vals_pred, entropy_vals, λ₁, H_climate, H0, T_star, τ_L,
    σ_INIT=σ_INIT_PRED, μ_init=μ_init_pred, DT_STEP=DT_STEP_PRED)
tlog("  Saved predictability.jld2")

# ─────────────────────────────────────────────────────────────────────────────
# Stage 7: Observation interval sensitivity
# ─────────────────────────────────────────────────────────────────────────────
tlog("\n[7/7] Interval Sensitivity")

p = make_params()
dt_det = t_det[2] - t_det[1]
τ_L = 1 / λ_sorted[1]

tlog("  τ_L = $(round(τ_L, digits=2))")
tlog("  Δt_obs values: $DT_OBS_VALUES")

slip_search_is = findfirst(x_det[1, WARMUP_IDX:end] .>= X1_SLIP_THRESHOLD)
largest_stride_is = round(Int, maximum(DT_OBS_VALUES) / dt_det)
T_START_IDX_IS = if !isnothing(slip_search_is)
    max(1, slip_search_is + WARMUP_IDX - 1 - 3 * largest_stride_is)
else
    500
end
tlog("  T_START_IDX = $T_START_IDX_IS (t = $(round(t_det[T_START_IDX_IS], digits=1)))")

max_end_idx = T_START_IDX_IS + largest_stride_is * N_OBS_IS
@assert max_end_idx <= length(t_det) "Trajectory too short for requested N_OBS × max(DT_OBS)"

x1n_is, x2n_is, x3n_is, _ = make_grid(x_det'; n_per_axis=N_GRID_COARSE, margin=GRID_MARGIN)
tlog("  Grid: $(N_GRID_COARSE)³ = $(N_GRID_COARSE^3) points")

p_prior_ref_is = gaussian_prior(x1n_is, x2n_is, x3n_is, [0.0, 0.0, 0.0], σ_PRIOR)

n_vals_is = length(DT_OBS_VALUES)
grid_rmse   = fill(NaN, n_vals_is)
grid_spread = fill(NaN, n_vals_is)
grid_zstd   = fill(NaN, n_vals_is)
grid_skill  = fill(NaN, n_vals_is)

prog_is = Progress(n_vals_is, 1, "  Interval sensitivity: ")
for (idt, dt_obs) in enumerate(DT_OBS_VALUES)
    tlog("\n  ━━━ dt_obs = $dt_obs  ($(round(dt_obs/τ_L, sigdigits=3)) τ_L) ━━━")

    stride_is = round(Int, dt_obs / dt_det)
    dt_sub_is = dt_obs / N_SUBSTEPS
    obs_indices_is = T_START_IDX_IS .+ stride_is .* (0:N_OBS_IS)
    x_true_obs_is = x_det[:, obs_indices_is[2:end]]

    rng_obs_is = Random.MersenneTwister(RNG_SEED_INTERVAL_OBS_BASE + idt)
    y_obs_is = x_true_obs_is[1, :] .+ σ_OBS .* randn(rng_obs_is, N_OBS_IS)

    p_current_is = copy(p_prior_ref_is)
    p_pred_is = similar(p_current_is)
    p_sub_is  = similar(p_current_is)
    p_post_is = similar(p_current_is)

    fm_is = build_flow_map(x1n_is, x2n_is, x3n_is, p, dt_sub_is; abstol=ABSTOL_DA, reltol=RELTOL_DA)
    g_mean_x1 = Float64[]
    g_std_x1  = Float64[]
    g_skill   = Float64[]
    grid_ok   = true

    for n in 1:N_OBS_IS
        copy!(p_sub_is, p_current_is)
        step_mass = Inf
        for _ in 1:N_SUBSTEPS
            step_mass = min(step_mass, transport!(p_pred_is, p_sub_is, fm_is, x1n_is, x2n_is, x3n_is))
            copy!(p_sub_is, p_pred_is)
        end

        if step_mass < MIN_STEP_MASS
            tlog("    WARNING: grid density collapsed at obs $n")
            grid_ok = false
            break
        end

        analysis_step!(p_post_is, p_pred_is, x1n_is, x2n_is, x3n_is, y_obs_is[n], σ_OBS)
        μ_po, σ²_po = posterior_mean_var(p_post_is, x1n_is, x2n_is, x3n_is)
        push!(g_mean_x1, μ_po[1])
        push!(g_std_x1, sqrt(max(σ²_po[1], 1e-30)))
        push!(g_skill, true_state_quantile(p_post_is, x1n_is, x2n_is, x3n_is, x_true_obs_is[:, n]))
        copy!(p_current_is, p_post_is)
    end

    if grid_ok && length(g_mean_x1) == N_OBS_IS
        z_grid = (x_true_obs_is[1, :] .- g_mean_x1) ./ g_std_x1
        grid_rmse[idt]   = sqrt(mean((g_mean_x1 .- x_true_obs_is[1, :]) .^ 2))
        grid_spread[idt] = mean(g_std_x1)
        grid_zstd[idt]   = std(z_grid)
        grid_skill[idt]  = mean(g_skill)
        tlog("    RMSE=$(round(grid_rmse[idt],digits=4))  spread=$(round(grid_spread[idt],digits=4))  z-std=$(round(grid_zstd[idt],digits=4))  mass score=$(round(grid_skill[idt],digits=4))")
    end
    next!(prog_is)
end

jldsave(joinpath(DATA_DIR, "interval_sensitivity.jld2");
    dt_obs_values=DT_OBS_VALUES, tau_L=τ_L,
    grid_rmse, grid_spread, grid_zstd, grid_skill)
tlog("  Saved interval_sensitivity.jld2")

tlog("\n── Interval Sensitivity Summary ──")
tlog("  dt_obs  dt/τL     Grid RMSE")
for (idt, dt_obs) in enumerate(DT_OBS_VALUES)
    ratio = round(dt_obs / τ_L, sigdigits=3)
    gr = isnan(grid_rmse[idt]) ? "  NaN    " : lpad(round(grid_rmse[idt], digits=4), 9)
    tlog("  $dt_obs\t$ratio\t$gr")
end

# ─────────────────────────────────────────────────────────────────────────────

tlog("\n=== All stages complete ===")
tlog("Finished: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))")

catch e
    tlog("\n=== Compute failed ===")
    tlog("Error: $e")
    rethrow(e)
finally
    close(_log_io)
end
