"""
Section 3: Grid-based Bayesian data assimilation — deterministic truth.

Algorithm (Al-Attar, Data Assimilation notes):
  - Prior: Gaussian PDF on 3D grid over attractor
  - Prediction: backward ODE + Jacobian-det tracking for each grid point
  - Analysis: Bayes update with scalar Gaussian observation of x₁
  - Reanalysis: push final posterior back to t=0

Run from the code/ directory (use multiple threads for speed):
  julia --project --threads=auto bayes_deterministic.jl
"""

using DifferentialEquations
using JLD2, Statistics, LinearAlgebra

include("src/SpringSlider.jl"); using .SpringSlider

const FIGURES_DIR = joinpath(@__DIR__, "..", "figures")
const PDF_DIR    = joinpath(@__DIR__, "..", "report", "figures")
const DATA_DIR = joinpath(@__DIR__, "data")
mkpath(FIGURES_DIR)
mkpath(DATA_DIR)
set_pdf_dir(PDF_DIR)

# ---------------------------------------------------------------------------
# Logging: tee output to terminal + file
# ---------------------------------------------------------------------------
const _log_io = open(joinpath(DATA_DIR, "bayes_det_log.txt"), "w")
tlog(args...) = (Base.println(args...); Base.println(_log_io, args...); flush(_log_io))

tlog("Threads available: $(Threads.nthreads())")

# ---------------------------------------------------------------------------
# Load deterministic trajectory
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
lyapunov_time = 1 / λ₁
tlog("Lyapunov time: $(round(lyapunov_time, digits=3))")

# ---------------------------------------------------------------------------
# Assimilation settings
# ---------------------------------------------------------------------------
p = make_params()
const N_OBS = 40
const DT_OBS = 4          # same as Section 3
const σ_OBS = 0.05
const N_GRID = 50           # same as Section 3
const σ_PRIOR = 1.5          # same as Section 3
const N_SUBSTEPS = 10
const DT_SUB = DT_OBS / N_SUBSTEPS

dt_det = t_det[2] - t_det[1]
stride = round(Int, DT_OBS / dt_det)

# Select observation window to span a stick-slip event (large x₁ spike).
# A window entirely in the inter-seismic creep phase (x₁ ≈ const) is uninformative.
# Place the window so the first slip event occurs ~ 3 obs intervals in.
const X1_SLIP_THRESHOLD = 2.0
const WARMUP_IDX = 200          # skip first 200 post-transient steps (~20 time units)
slip_search = findfirst(x_det[1, WARMUP_IDX:end] .>= X1_SLIP_THRESHOLD)
T_START_IDX = if !isnothing(slip_search)
    slip_idx_abs = slip_search + WARMUP_IDX - 1   # index in post-transient trajectory
    # Start 3 DT_OBS before the slip so the event falls within the obs window
    max(1, slip_idx_abs - 3 * stride)
else
    500  # fallback
end
tlog("T_START_IDX = $T_START_IDX  (t = $(round(t_det[T_START_IDX], digits=1)))")

obs_indices = T_START_IDX .+ stride .* (0:N_OBS)

t_ref = t_det[obs_indices]
x_ref = x_det[:, obs_indices]
t_obs = t_ref[2:end]            # observation times (not t=0)
x_true_obs = x_ref[:, 2:end]   # true states at observation times

# Generate synthetic noisy observations of x₁
using Random
rng = Random.MersenneTwister(42)
y_obs = x_true_obs[1, :] .+ σ_OBS .* randn(rng, N_OBS)

tlog("Observation times: $(round.(t_obs, digits=1))")
tlog("True x₁ at obs: $(round.(x_true_obs[1,:], digits=3))")
tlog("Noisy y_obs:     $(round.(y_obs, digits=3))")

# ---------------------------------------------------------------------------
# Build grid from attractor bounding box
# ---------------------------------------------------------------------------
traj_full = x_det'   # n_t × 3
x1_nodes, x2_nodes, x3_nodes, dx = make_grid(traj_full; n_per_axis=N_GRID, margin=0.2)
tlog("\nGrid: $(N_GRID)³ = $(N_GRID^3) points")
tlog("  x₁: [$(round(x1_nodes[1],digits=3)), $(round(x1_nodes[end],digits=3))]")
tlog("  x₂: [$(round(x2_nodes[1],digits=3)), $(round(x2_nodes[end],digits=3))]")
tlog("  x₃: [$(round(x3_nodes[1],digits=3)), $(round(x3_nodes[end],digits=3))]")

# ---------------------------------------------------------------------------
# Initial prior: uninformative Gaussian centred at x₁=0 (not the true state)
# ---------------------------------------------------------------------------
μ₀ = x_ref[:, 1]        # true initial state (kept for reference/reanalysis only)
μ_prior = [0.0, 0.0, 0.0]
p_prior = gaussian_prior(x1_nodes, x2_nodes, x3_nodes, μ_prior, σ_PRIOR)
tlog("\nInitial prior set: μ_prior = $(round.(μ_prior, digits=4)),  σ = $σ_PRIOR")
tlog("  (True initial state: μ₀ = $(round.(μ₀, digits=4)))")

# Save initial prior for reanalysis comparison
p_prior0 = copy(p_prior)

# ---------------------------------------------------------------------------
# Prediction-analysis loop
# ---------------------------------------------------------------------------
prior_marg_hist = Vector{Vector{Float64}}()
post_marg_hist = Vector{Vector{Float64}}()
prior_mean_hist = Vector{Vector{Float64}}()
prior_var_hist = Vector{Vector{Float64}}()
post_mean_hist = Vector{Vector{Float64}}()
post_var_hist = Vector{Vector{Float64}}()
skill_det = Float64[]
kl_hist   = Float64[]    # D_KL(posterior ‖ prediction) at each analysis step

# Dense prior/posterior timelines (N_OBS × N_SUBSTEPS entries) for higher-resolution heatmap
t_prior_dense = Float64[]
prior_marg_dense = Vector{Vector{Float64}}()
t_post_dense = Float64[]
post_marg_dense = Vector{Vector{Float64}}()

p_current = copy(p_prior)
p_pred = similar(p_current)
p_post = similar(p_current)
p_sub = similar(p_current)   # scratch buffer for sub-steps

    # Arrays for forward-backward RTS smoother
    p_f_history = Vector{Array{Float64, 3}}()
    p_p_history = Vector{Array{Float64, 3}}()
    push!(p_f_history, copy(p_prior))

# Seed the dense timelines with the initial prior at t_ref[1] so the
# N(0, σ_PRIOR) Gaussian is visible as the first column of the heatmap
let marg0 = marginal_x1(p_prior, x1_nodes, x2_nodes, x3_nodes)
    push!(t_prior_dense, t_ref[1])
    push!(prior_marg_dense, marg0)
    push!(t_post_dense, t_ref[1])
    push!(post_marg_dense, copy(marg0))
end

tlog("\n--- Prediction-Analysis loop ---")
for n in 1:N_OBS
    tlog("  Observation $n / $N_OBS  (t = $(round(t_obs[n], digits=2)))")

    # --- Prediction step (sub-steps for dense heatmap) ---
    t_n_start = n == 1 ? t_ref[1] : t_obs[n-1]
    copy!(p_sub, p_current)
    @time for s in 1:N_SUBSTEPS
        predict_step!(p_pred, p_sub, x1_nodes, x2_nodes, x3_nodes,
            p, DT_SUB; abstol=1e-8, reltol=1e-8)
        t_sub = t_n_start + s * DT_SUB
        marg = marginal_x1(p_pred, x1_nodes, x2_nodes, x3_nodes)
        push!(t_prior_dense, t_sub)
        push!(prior_marg_dense, marg)
        push!(t_post_dense, t_sub)
        push!(post_marg_dense, copy(marg))
        push!(p_p_history, copy(p_pred))
        push!(p_f_history, copy(p_pred)) # Will be overwritten if observation step
        copy!(p_sub, p_pred)
    end
    # p_pred now holds the prior at t_obs[n] (= last sub-step)

    # Record prior marginal and moments
    push!(prior_marg_hist, marginal_x1(p_pred, x1_nodes, x2_nodes, x3_nodes))
    μ_pr, σ²_pr = posterior_mean_var(p_pred, x1_nodes, x2_nodes, x3_nodes)
    push!(prior_mean_hist, μ_pr)
    push!(prior_var_hist, σ²_pr)

    # --- Analysis step ---
    analysis_step!(p_post, p_pred, x1_nodes, x2_nodes, x3_nodes, y_obs[n], σ_OBS)

    # Overwrite the last post_marg_dense entry (at t_obs[n]) with true posterior
    post_marg_dense[end] = marginal_x1(p_post, x1_nodes, x2_nodes, x3_nodes)
    p_f_history[end] = copy(p_post)

    # Record posterior marginal and moments
    push!(post_marg_hist, marginal_x1(p_post, x1_nodes, x2_nodes, x3_nodes))
    μ_po, σ²_po = posterior_mean_var(p_post, x1_nodes, x2_nodes, x3_nodes)
    push!(post_mean_hist, μ_po)
    push!(post_var_hist, σ²_po)

    # Tracking skill: quantile of true state in posterior
    q = true_state_quantile(p_post, x1_nodes, x2_nodes, x3_nodes, x_true_obs[:, n])
    push!(skill_det, q)

    # KL divergence: information gained from this observation
    kl = kl_divergence(p_post, p_pred, x1_nodes, x2_nodes, x3_nodes)
    push!(kl_hist, kl)

    tlog("    Prior  mean x₁ = $(round(μ_pr[1], digits=4)),  std = $(round(sqrt(σ²_pr[1]), digits=4))")
    tlog("    Post   mean x₁ = $(round(μ_po[1], digits=4)),  std = $(round(sqrt(σ²_po[1]), digits=4))")
    tlog("    True   x₁     = $(round(x_true_obs[1,n], digits=4)),  skill = $(round(q, digits=3)),  KL = $(round(kl, digits=4))")

    global p_current = copy(p_post)
end

# ---------------------------------------------------------------------------
# Reanalysis: push final posterior back to t=0
# ---------------------------------------------------------------------------
tlog("\n--- Reanalysis ---")
T_back = N_OBS * DT_OBS
tlog("  Pushing posterior back by T = $T_back time units...")
@time p_reana = reanalysis(p_current, x1_nodes, x2_nodes, x3_nodes, p, T_back;
    abstol=1e-8, reltol=1e-8)

marg_prior0 = marginal_x1(p_prior0, x1_nodes, x2_nodes, x3_nodes)
marg_reana = marginal_x1(p_reana, x1_nodes, x2_nodes, x3_nodes)
μ_reana, σ²_reana = posterior_mean_var(p_reana, x1_nodes, x2_nodes, x3_nodes)

tlog("  Reanalysis mean x₁ = $(round(μ_reana[1], digits=4))")
tlog("  Reanalysis std  x₁ = $(round(sqrt(σ²_reana[1]), digits=4))")
tlog("  True initial  x₁  = $(round(μ₀[1], digits=4))")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
tlog("\n--- Plotting ---")

# Z-scores: posterior (filter) and prior (prediction-only, no obs assimilated)
z_scores_det = [(x_true_obs[1, n] - post_mean_hist[n][1]) / sqrt(post_var_hist[n][1])
                for n in 1:N_OBS]
z_scores_prior_det = [(x_true_obs[1, n] - prior_mean_hist[n][1]) / sqrt(prior_var_hist[n][1])
                      for n in 1:N_OBS]
tlog("  Posterior z-scores: $(round.(z_scores_det, digits=3))")
tlog("  Prior    z-scores: $(round.(z_scores_prior_det, digits=3))")

det_window_idx = obs_indices[1]:obs_indices[end]
tlog("  Computing smoother history...")
    smoother_marginals = smoother_history(p_f_history, p_p_history, x1_nodes, x2_nodes, x3_nodes, p, DT_SUB; abstol=1e-8, reltol=1e-8)

    
    z_scores_smooth = Float64[]
    for n in 1:N_OBS
        idx = 1 + n * N_SUBSTEPS
        marg = smoother_marginals[idx]
        dx1 = step(x1_nodes)
        mu = sum(x1_nodes .* marg) * dx1
        var = sum((x1_nodes .- mu).^2 .* marg) * dx1
        push!(z_scores_smooth, (x_true_obs[1, n] - mu) / sqrt(var))
    end
    tlog("  Smoother z-scores: $(round.(z_scores_smooth, digits=3))")

    plot_assimilation(t_obs, post_marg_dense, smoother_marginals, x1_nodes, x_true_obs[1, :];
    title="Deterministic truth",
    t_prior=t_prior_dense,
    t_post=t_post_dense,
    det_line=(t_det[det_window_idx], x_det[1, det_window_idx]),
    outpath=joinpath(FIGURES_DIR, "fig4_bayes_det_assimilation.png"))

plot_reanalysis(x1_nodes, marg_prior0, marg_reana;
    x_true_0=μ₀[1],
    outpath=joinpath(FIGURES_DIR, "fig4b_bayes_det_reanalysis.png"))
tlog("  Saved assimilation and reanalysis figures")

# ---------------------------------------------------------------------------
# Figure A: density snapshots — prediction × likelihood = posterior
# ---------------------------------------------------------------------------
tlog("\n--- Figure A: DA snapshots ---")
const SNAP_OBS = [1, 4, 7, 10]   # observation indices to snapshot (1-indexed)

snap_t = [t_obs[n] for n in SNAP_OBS]
snap_true_x1 = [x_true_obs[1, n] for n in SNAP_OBS]
snap_y_obs_vals = [y_obs[n] for n in SNAP_OBS]
snap_prior_marg = [prior_marg_hist[n] for n in SNAP_OBS]
snap_post_marg = [post_marg_hist[n] for n in SNAP_OBS]

plot_kl_divergence(t_obs, kl_hist, x_true_obs[1, :];
    title="Deterministic truth",
    outpath=joinpath(FIGURES_DIR, "figE2a_kl_det.png"))
tlog("  Saved figE2a_kl_det.png")

plot_da_snapshots(x1_nodes, marg_prior0,
    snap_prior_marg, snap_post_marg,
    snap_true_x1, snap_y_obs_vals, snap_t, SNAP_OBS;
    σ_obs=σ_OBS,
    outpath=joinpath(FIGURES_DIR, "fig4c_da_snapshots.png"))
tlog("  Saved fig4c_da_snapshots.png")

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
jldsave(joinpath(DATA_DIR, "bayes_det.jld2");
    t_obs, y_obs, x_true_obs, μ₀,
    x1_nodes=collect(x1_nodes),
    x2_nodes=collect(x2_nodes),
    x3_nodes=collect(x3_nodes),
    prior_marg_hist, post_marg_hist,
    prior_mean_hist, prior_var_hist,
    post_mean_hist, post_var_hist,
    skill_det, z_scores_det, z_scores_prior_det, z_scores_smooth_det=z_scores_smooth,
    marg_prior0, marg_reana, kl_hist)
tlog("  Saved bayes_det.jld2")

tlog("\n=== Section 3 complete ===")
tlog("  Mean tracking skill: $(round(mean(skill_det), digits=3))")
close(_log_io)
