"""
Sections 3+4: IEnKF data assimilation — deterministic truth + SDE truth.

Requires: data/deterministic.jld2
Produces: data/enkf_det.jld2, data/enkf_sde.jld2, data/enkf_sde_x23.jld2
"""

using DifferentialEquations, StochasticDiffEq
using JLD2, Statistics, Random

include("src/SpringSlider.jl");
using .SpringSlider;
include("params.jl")

const DATA_DIR = joinpath(@__DIR__, "data")

println("── Sections 3+4: IEnKF Data Assimilation ──")

# Load deterministic trajectory
d = jldopen(joinpath(DATA_DIR, "deterministic.jld2"), "r")
t_det = d["t"];
x_det = d["x"];
close(d)

p = make_params()
dt_det = t_det[2] - t_det[1]

# Common observation setup (identical to compute_3_bayes.jl for fair comparison)
stride_bayes = round(Int, DT_OBS_BAYES / dt_det)

slip_search = findfirst(x_det[1, WARMUP_IDX:end] .>= X1_SLIP_THRESHOLD)
T_START_IDX = if !isnothing(slip_search)
    max(1, slip_search + WARMUP_IDX - 1 - 3 * stride_bayes)
else
    500
end

obs_indices   = T_START_IDX .+ stride_bayes .* (0:N_OBS_BAYES)
t_obs_bayes   = t_det[obs_indices[2:end]]
t_start_bayes = t_det[obs_indices[1]]
println("  Observation window: t ∈ [$(round(t_start_bayes, digits=1)), $(round(t_obs_bayes[end], digits=1))]")
println("  Ensemble size: $N_ENKF  iterations: $N_ITER_IENKF  inflation: $ENKF_INFLATION")

# Deterministic window for plotting
det_window_idx = obs_indices[1]:obs_indices[end]
det_window_t   = t_det[det_window_idx]
det_window_x1  = x_det[1, det_window_idx]

# ---------------------------------------------------------------------------
# Section 3: Deterministic truth
# ---------------------------------------------------------------------------
println("\n  ── Section 3: Deterministic truth ──")
x_true_det = x_det[:, obs_indices[2:end]]
μ₀_det     = x_det[:, obs_indices[1]]
rng_det    = Random.MersenneTwister(RNG_SEED_BAYES_DET)
y_obs_det  = x_true_det[1, :] .+ σ_OBS .* randn(rng_det, N_OBS_BAYES)

r_det = run_enkf(t_obs_bayes, y_obs_det, x_true_det, t_start_bayes, p;
    N=N_ENKF, DT_OBS=Float64(DT_OBS_BAYES), σ_obs=σ_OBS, σ_prior=σ_PRIOR,
    n_iter=N_ITER_IENKF, inflation=ENKF_INFLATION, rng_seed=RNG_SEED_BAYES_DET,
    x0=μ₀_det)

jldsave(joinpath(DATA_DIR, "enkf_det.jld2");
    t_obs=t_obs_bayes, y_obs=y_obs_det, x_true_obs=x_true_det, μ₀=μ₀_det,
    post_mean_hist=r_det.post_mean_hist, post_var_hist=r_det.post_var_hist,
    prior_mean_hist=r_det.prior_mean_hist, prior_var_hist=r_det.prior_var_hist,
    skill_det=r_det.skill, skill_smooth_det=r_det.skill_smooth,
    z_scores_det=r_det.z_scores, z_scores_prior_det=r_det.z_scores_prior,
    z_scores_smooth_det=r_det.z_scores_smooth,
    ens_f_hist=r_det.ens_f_hist, ens_s_hist=r_det.ens_s_hist,
    ens_mean_x1_dense=r_det.ens_mean_x1_dense,
    ens_std_x1_dense=r_det.ens_std_x1_dense,
    t_dense=r_det.t_dense,
    det_window_t, det_window_x1)
println("  Saved enkf_det.jld2  (mean skill = $(round(mean(r_det.skill), digits=3)))")

# ---------------------------------------------------------------------------
# Section 4: SDE truth — noise on x₁
# ---------------------------------------------------------------------------
println("\n  ── Section 4: SDE truth (x₁ noise) ──")
p_sde_bayes   = make_params(; σ=σ_SDE, ν=ν_RAD)
u0_sde_bayes  = x_det[:, T_START_IDX]
t_end_sde     = t_start_bayes + (N_OBS_BAYES + 1) * DT_OBS_BAYES + 1.0

rng_sde_bayes = Random.MersenneTwister(RNG_SEED_BAYES_SDE)
prob_sde = SDEProblem(ode!, sde_diffusion!, u0_sde_bayes,
    (t_start_bayes, t_end_sde), p_sde_bayes; noise_rate_prototype=zeros(3))
sol_sde = solve(prob_sde, EulerHeun(); dt=0.0005, saveat=DT_OBS_BAYES / 10, verbose=false)

x_sde_at_obs = Matrix{Float64}(undef, 3, N_OBS_BAYES)
for (n, t_n) in enumerate(t_obs_bayes)
    idx = argmin(abs.(sol_sde.t .- t_n))
    x_sde_at_obs[:, n] = sol_sde.u[idx]
end
y_obs_sde = x_sde_at_obs[1, :] .+ σ_OBS .* randn(rng_sde_bayes, N_OBS_BAYES)

r_sde = run_enkf(t_obs_bayes, y_obs_sde, x_sde_at_obs, t_start_bayes, p;
    N=N_ENKF, DT_OBS=Float64(DT_OBS_BAYES), σ_obs=σ_OBS, σ_prior=0.1,
    n_iter=N_ITER_IENKF, inflation=ENKF_INFLATION, rng_seed=RNG_SEED_BAYES_SDE,
    Q_diag=[σ_SDE^2 * DT_OBS_BAYES, 0.0, 0.0], x0=u0_sde_bayes)

t_sde_dense  = filter(t_ -> t_ >= t_start_bayes && t_ <= t_start_bayes + N_OBS_BAYES * DT_OBS_BAYES + 0.1, sol_sde.t)
x1_sde_dense = [sol_sde(t_)[1] for t_ in t_sde_dense]

jldsave(joinpath(DATA_DIR, "enkf_sde.jld2");
    t_obs_abs=t_obs_bayes, y_obs_sde, x_sde_at_obs, x_sde_initial=u0_sde_bayes, σ_SDE,
    post_mean_hist=r_sde.post_mean_hist, post_var_hist=r_sde.post_var_hist,
    prior_mean_hist=r_sde.prior_mean_hist, prior_var_hist=r_sde.prior_var_hist,
    skill_sde=r_sde.skill, skill_smooth_sde=r_sde.skill_smooth,
    z_scores_sde=r_sde.z_scores, z_scores_prior_sde=r_sde.z_scores_prior,
    z_scores_smooth_sde=r_sde.z_scores_smooth,
    ens_f_hist=r_sde.ens_f_hist, ens_s_hist=r_sde.ens_s_hist,
    ens_mean_x1_dense=r_sde.ens_mean_x1_dense,
    ens_std_x1_dense=r_sde.ens_std_x1_dense,
    t_dense=r_sde.t_dense,
    t_sde_dense, x1_sde_dense,
    det_window_t, det_window_x1)
println("  Saved enkf_sde.jld2  (mean skill = $(round(mean(r_sde.skill), digits=3)))")

# ---------------------------------------------------------------------------
# Section 4b: SDE truth — noise on x₂, x₃
# ---------------------------------------------------------------------------
println("\n  ── Section 4b: SDE truth (x₂x₃ noise) ──")
p_sde_x23     = make_params(; σ=σ_SDE_X23, ν=ν_RAD)
u0_sde_x23    = x_det[:, T_START_IDX]
t_end_sde_x23 = t_start_bayes + (N_OBS_BAYES + 1) * DT_OBS_BAYES + 1.0

rng_sde_x23 = Random.MersenneTwister(RNG_SEED_BAYES_SDE_X23)
prob_sde_x23 = SDEProblem(ode!, sde_diffusion_x23!, u0_sde_x23,
    (t_start_bayes, t_end_sde_x23), p_sde_x23; noise_rate_prototype=zeros(3))
sol_sde_x23 = solve(prob_sde_x23, EulerHeun(); dt=0.0005, saveat=DT_OBS_BAYES / 10, verbose=false)

x_sde_x23_at_obs = Matrix{Float64}(undef, 3, N_OBS_BAYES)
for (n, t_n) in enumerate(t_obs_bayes)
    idx = argmin(abs.(sol_sde_x23.t .- t_n))
    x_sde_x23_at_obs[:, n] = sol_sde_x23.u[idx]
end
y_obs_sde_x23 = x_sde_x23_at_obs[1, :] .+ σ_OBS .* randn(rng_sde_x23, N_OBS_BAYES)

r_sde_x23 = run_enkf(t_obs_bayes, y_obs_sde_x23, x_sde_x23_at_obs, t_start_bayes, p;
    N=N_ENKF, DT_OBS=Float64(DT_OBS_BAYES), σ_obs=σ_OBS, σ_prior=0.1,
    n_iter=N_ITER_IENKF, inflation=1.3, rng_seed=RNG_SEED_BAYES_SDE_X23,
    Q_diag=[σ_SDE_X23^2 * DT_OBS_BAYES, σ_SDE_X23^2 * DT_OBS_BAYES, σ_SDE_X23^2 * DT_OBS_BAYES], x0=u0_sde_x23)

t_sde_x23_dense  = filter(t_ -> t_ >= t_start_bayes && t_ <= t_start_bayes + N_OBS_BAYES * DT_OBS_BAYES + 0.1, sol_sde_x23.t)
x1_sde_x23_dense = [sol_sde_x23(t_)[1] for t_ in t_sde_x23_dense]

jldsave(joinpath(DATA_DIR, "enkf_sde_x23.jld2");
    t_obs_abs=t_obs_bayes, y_obs_sde=y_obs_sde_x23,
    x_sde_at_obs=x_sde_x23_at_obs, x_sde_initial=u0_sde_x23, σ_SDE,
    post_mean_hist=r_sde_x23.post_mean_hist, post_var_hist=r_sde_x23.post_var_hist,
    prior_mean_hist=r_sde_x23.prior_mean_hist, prior_var_hist=r_sde_x23.prior_var_hist,
    skill_sde=r_sde_x23.skill, skill_smooth_sde=r_sde_x23.skill_smooth,
    z_scores_sde=r_sde_x23.z_scores, z_scores_prior_sde=r_sde_x23.z_scores_prior,
    z_scores_smooth_sde=r_sde_x23.z_scores_smooth,
    ens_f_hist=r_sde_x23.ens_f_hist, ens_s_hist=r_sde_x23.ens_s_hist,
    ens_mean_x1_dense=r_sde_x23.ens_mean_x1_dense,
    ens_std_x1_dense=r_sde_x23.ens_std_x1_dense,
    t_dense=r_sde_x23.t_dense,
    t_sde_dense=t_sde_x23_dense, x1_sde_dense=x1_sde_x23_dense,
    det_window_t, det_window_x1)
println("  Saved enkf_sde_x23.jld2  (mean skill = $(round(mean(r_sde_x23.skill), digits=3)))")

println("\n── Summary ──")
println("  Mean skill — det: $(round(mean(r_det.skill), digits=3)),  SDE(x₁): $(round(mean(r_sde.skill), digits=3)),  SDE(x₂x₃): $(round(mean(r_sde_x23.skill), digits=3))")
println("  Mean z-std — det: $(round(std(r_det.z_scores), digits=3)),  SDE(x₁): $(round(std(r_sde.z_scores), digits=3)),  SDE(x₂x₃): $(round(std(r_sde_x23.z_scores), digits=3))")
