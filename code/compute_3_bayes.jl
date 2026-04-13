"""
Sections 3+4: Bayesian data assimilation — deterministic truth + SDE truth.

Requires: data/deterministic.jld2
Produces: data/bayes_det.jld2, data/bayes_sde.jld2
"""

using DifferentialEquations, StochasticDiffEq
using JLD2, Statistics, Random

include("src/SpringSlider.jl");
using .SpringSlider;
include("params.jl")

const DATA_DIR = joinpath(@__DIR__, "data")

println("── Sections 3+4: Bayesian Data Assimilation ──")

# Load deterministic trajectory
d = jldopen(joinpath(DATA_DIR, "deterministic.jld2"), "r")
t_det = d["t"];
x_det = d["x"];
close(d)

p = make_params()
dt_det = t_det[2] - t_det[1]

# Common Bayesian DA setup
stride_bayes = round(Int, DT_OBS_BAYES / dt_det)  # index stride between observations

slip_search = findfirst(x_det[1, WARMUP_IDX:end] .>= X1_SLIP_THRESHOLD)
T_START_IDX = if !isnothing(slip_search)
    max(1, slip_search + WARMUP_IDX - 1 - 3 * stride_bayes)  # start 3 obs before first slip
else
    500
end

obs_indices = T_START_IDX .+ stride_bayes .* (0:N_OBS_BAYES)
t_obs_bayes = t_det[obs_indices[2:end]]
t_start_bayes = t_det[obs_indices[1]]
println("  Observation window: t ∈ [$(round(t_start_bayes, digits=1)), $(round(t_obs_bayes[end], digits=1))]")

# Grid (shared between det and SDE cases)
x1_nodes_b, x2_nodes_b, x3_nodes_b, _ = make_grid(x_det'; n_per_axis=N_GRID, margin=0.2)
println("  Grid: $(N_GRID)³ = $(N_GRID^3) points")

# Deterministic window for plotting
det_window_idx = obs_indices[1]:obs_indices[end]
det_window_t = t_det[det_window_idx]
det_window_x1 = x_det[1, det_window_idx]

# ---------------------------------------------------------------------------
# Section 3: Deterministic truth
# ---------------------------------------------------------------------------
println("\n  ── Section 3: Deterministic truth ──")
x_true_det = x_det[:, obs_indices[2:end]]
μ₀_det = x_det[:, obs_indices[1]]
rng_det = Random.MersenneTwister(RNG_SEED_BAYES_DET)
y_obs_det = x_true_det[1, :] .+ σ_OBS .* randn(rng_det, N_OBS_BAYES)

r_det = run_assimilation(t_obs_bayes, y_obs_det, x_true_det, t_start_bayes,
    x1_nodes_b, x2_nodes_b, x3_nodes_b, p;
    DT_OBS=DT_OBS_BAYES, σ_obs=σ_OBS, n_substeps=N_SUBSTEPS, σ_prior=σ_PRIOR)

jldsave(joinpath(DATA_DIR, "bayes_det.jld2");
    t_obs=t_obs_bayes, y_obs=y_obs_det, x_true_obs=x_true_det, μ₀=μ₀_det,
    x1_nodes=collect(x1_nodes_b), x2_nodes=collect(x2_nodes_b), x3_nodes=collect(x3_nodes_b),
    prior_marg_hist=r_det.prior_marg_hist, post_marg_hist=r_det.post_marg_hist,
    prior_mean_hist=r_det.prior_mean_hist, prior_var_hist=r_det.prior_var_hist,
    post_mean_hist=r_det.post_mean_hist, post_var_hist=r_det.post_var_hist,
    skill_det=r_det.skill, skill_smooth_det=r_det.skill_smooth, kl_hist=r_det.kl_hist,
    z_scores_det=r_det.z_scores, z_scores_prior_det=r_det.z_scores_prior,
    z_scores_smooth_det=r_det.z_scores_smooth,
    marg_prior0=r_det.marg_prior0, marg_reana=r_det.marg_reana,
    t_prior_dense=r_det.t_prior_dense, prior_marg_dense=r_det.prior_marg_dense,
    t_post_dense=r_det.t_post_dense, post_marg_dense=r_det.post_marg_dense,
    smoother_marginals=r_det.smoother_marginals,
    det_window_t, det_window_x1)
println("  Saved bayes_det.jld2  (mean skill = $(round(mean(r_det.skill), digits=3)))")

# ---------------------------------------------------------------------------
# Section 4: SDE truth
# ---------------------------------------------------------------------------
println("\n  ── Section 4: SDE truth ──")
p_sde_bayes = make_params(; σ=σ_SDE, ν=ν_RAD)
u0_sde_bayes = x_det[:, T_START_IDX]
t_end_sde_bayes = t_start_bayes + (N_OBS_BAYES + 1) * DT_OBS_BAYES + 1.0

rng_sde_bayes = Random.MersenneTwister(RNG_SEED_BAYES_SDE)
prob_sde_bayes = SDEProblem(ode!, sde_diffusion!, u0_sde_bayes,
    (t_start_bayes, t_end_sde_bayes), p_sde_bayes;
    noise_rate_prototype=zeros(3))
sol_sde_bayes = solve(prob_sde_bayes, EulerHeun();
    dt=0.0005, saveat=DT_OBS_BAYES / 10, verbose=false)

# Interpolate SDE truth at observation times
x_sde_at_obs = Matrix{Float64}(undef, 3, N_OBS_BAYES)
for (n, t_n) in enumerate(t_obs_bayes)
    idx = argmin(abs.(sol_sde_bayes.t .- t_n))
    x_sde_at_obs[:, n] = sol_sde_bayes.u[idx]
end
y_obs_sde_bayes = x_sde_at_obs[1, :] .+ σ_OBS .* randn(rng_sde_bayes, N_OBS_BAYES)

r_sde = run_assimilation(t_obs_bayes, y_obs_sde_bayes, x_sde_at_obs, t_start_bayes,
    x1_nodes_b, x2_nodes_b, x3_nodes_b, p;
    DT_OBS=DT_OBS_BAYES, σ_obs=σ_OBS, n_substeps=N_SUBSTEPS, σ_prior=σ_PRIOR)

# Dense SDE trajectory for plotting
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
    t_prior_dense=r_sde.t_prior_dense, prior_marg_dense=r_sde.prior_marg_dense,
    t_post_dense=r_sde.t_post_dense, post_marg_dense=r_sde.post_marg_dense,
    smoother_marginals=r_sde.smoother_marginals,
    t_sde_dense, x1_sde_dense,
    det_window_t, det_window_x1)
println("  Saved bayes_sde.jld2  (mean skill = $(round(mean(r_sde.skill), digits=3)))")

# ---------------------------------------------------------------------------
# Section 4b: SDE truth — noise on x₂, x₃
# ---------------------------------------------------------------------------
println("\n  ── Section 4b: SDE truth (x₂x₃ noise) ──")
p_sde_x23_bayes = make_params(; σ=σ_SDE_X23, ν=ν_RAD)
u0_sde_x23_bayes = x_det[:, T_START_IDX]
t_end_sde_x23_bayes = t_start_bayes + (N_OBS_BAYES + 1) * DT_OBS_BAYES + 1.0

rng_sde_x23_bayes = Random.MersenneTwister(RNG_SEED_BAYES_SDE_X23)
prob_sde_x23_bayes = SDEProblem(ode!, sde_diffusion_x23!, u0_sde_x23_bayes,
    (t_start_bayes, t_end_sde_x23_bayes), p_sde_x23_bayes;
    noise_rate_prototype=zeros(3))
sol_sde_x23_bayes = solve(prob_sde_x23_bayes, EulerHeun();
    dt=0.0005, saveat=DT_OBS_BAYES / 10, verbose=false)

# Interpolate SDE x23 truth at observation times
x_sde_x23_at_obs = Matrix{Float64}(undef, 3, N_OBS_BAYES)
for (n, t_n) in enumerate(t_obs_bayes)
    idx = argmin(abs.(sol_sde_x23_bayes.t .- t_n))
    x_sde_x23_at_obs[:, n] = sol_sde_x23_bayes.u[idx]
end
y_obs_sde_x23_bayes = x_sde_x23_at_obs[1, :] .+ σ_OBS .* randn(rng_sde_x23_bayes, N_OBS_BAYES)

r_sde_x23 = run_assimilation(t_obs_bayes, y_obs_sde_x23_bayes, x_sde_x23_at_obs, t_start_bayes,
    x1_nodes_b, x2_nodes_b, x3_nodes_b, p;
    DT_OBS=DT_OBS_BAYES, σ_obs=σ_OBS, n_substeps=N_SUBSTEPS, σ_prior=σ_PRIOR)

# Dense SDE x23 trajectory for plotting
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
    t_prior_dense=r_sde_x23.t_prior_dense, prior_marg_dense=r_sde_x23.prior_marg_dense,
    t_post_dense=r_sde_x23.t_post_dense, post_marg_dense=r_sde_x23.post_marg_dense,
    smoother_marginals=r_sde_x23.smoother_marginals,
    t_sde_dense=t_sde_x23_dense, x1_sde_dense=x1_sde_x23_dense,
    det_window_t, det_window_x1)
println("  Saved bayes_sde_x23.jld2  (mean skill = $(round(mean(r_sde_x23.skill), digits=3)))")

println("  Mean skill — det: $(round(mean(r_det.skill), digits=3)),  SDE(x₁): $(round(mean(r_sde.skill), digits=3)),  SDE(x₂x₃): $(round(mean(r_sde_x23.skill), digits=3))")
