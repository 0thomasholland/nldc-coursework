"""
Section 2: SDE extension — ensemble of stochastic spring-slider trajectories.

Produces:
  - Ensemble overlay plots at 3 noise amplitudes
  - Stick-slip recurrence histogram comparison

Run from the code/ directory:
  julia --project --threads=auto sde_analysis.jl
"""

using DifferentialEquations, StochasticDiffEq
using JLD2, Statistics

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
const _log_io = open(joinpath(DATA_DIR, "sde_log.txt"), "w")
tlog(args...) = (Base.println(args...); Base.println(_log_io, args...); flush(_log_io))

# ---------------------------------------------------------------------------
# Load deterministic trajectory (if available) for comparison
# ---------------------------------------------------------------------------
det_file = joinpath(DATA_DIR, "deterministic.jld2")
if isfile(det_file)
    tlog("[ Info: Loading deterministic trajectory ]")
    jldopen(det_file, "r") do f
        global t_det = f["t"]
        global x_det = f["x"]
    end
else
    tlog("[ Warn: deterministic.jld2 not found; run deterministic_analysis.jl first ]")
    p_det = make_params()
    u0 = [0.05, 0.0, 0.0]
    sol_det = solve(ODEProblem(ode!, u0, (0.0, 4000.0), p_det),
        Vern9(); abstol=1e-10, reltol=1e-10, saveat=0.1)
    idx = findfirst(sol_det.t .>= 400.0)
    global t_det = sol_det.t[idx:end]
    global x_det = Array(sol_det)[:, idx:end]
end

# ---------------------------------------------------------------------------
# SDE ensemble parameters
# ---------------------------------------------------------------------------
const N_ENSEMBLE = 200
const σ_VALS = [0.005, 0.01, 0.02]   # bracketing the Gualandi et al. physical noise scale
const ν_RAD = 0.001   # small radiation damping — consistent with deterministic run (~1% effect)
const T_SDE_START = 400.0          # start on attractor (post-transient)
const T_SDE_END = 800.0          # 500 time units — sufficient for spread/recurrence
const TSPAN_SDE = (T_SDE_START, T_SDE_END)
const SAVEAT_SDE = 0.1
u0_sde = x_det[:, 1]              # attractor point at t=400
# deterministic.jld2 now uses ν=ν_RAD, so x_det is already on the same attractor

# Expected time axis for SDE (fixed-step → exact length)
t_sde = collect(range(T_SDE_START, T_SDE_END; step=SAVEAT_SDE))
const N_T_SDE = length(t_sde)

# Threshold for defining a 'stick-slip event' (large x₁ pulse)
const X1_THRESHOLD = 2.0

# ---------------------------------------------------------------------------
# Run ensembles (parallelise over trajectories)
# ---------------------------------------------------------------------------
tlog("\n--- Running SDE ensembles  (t ∈ [$(T_SDE_START), $(T_SDE_END)], saveat=$(SAVEAT_SDE)) ---")

ensemble_x1 = Vector{Matrix{Float64}}(undef, length(σ_VALS))
intervals_sde = Vector{Vector{Float64}}(undef, length(σ_VALS))

for (iσ, σ) in enumerate(σ_VALS)
    tlog("  σ = $σ  ($(N_ENSEMBLE) trajectories, $(Threads.nthreads()) threads)...")
    p_sde = make_params(; σ, ν=ν_RAD)
    x1_mat = fill(NaN, N_T_SDE, N_ENSEMBLE)

    Threads.@threads for itraj in 1:N_ENSEMBLE
        prob = SDEProblem(ode!, sde_diffusion!, u0_sde, TSPAN_SDE, p_sde)
        sol = solve(prob, EulerHeun(); dt=0.001, saveat=SAVEAT_SDE, verbose=false)
        n = min(length(sol.t), N_T_SDE)
        x1_mat[1:n, itraj] = sol[1, 1:n]
        if sol.retcode != ReturnCode.Success
            tlog("  [ Warn: traj $itraj failed at t=$(sol.t[end]) (retcode=$(sol.retcode)) ]")
        end
    end
    ensemble_x1[iσ] = x1_mat

    # Inter-event intervals pooled across all ensemble members.
    # Using only trajectory 1 gave ~5 intervals per σ — invisible in histogram.
    # Pooling 200 trajectories gives ~1000 intervals per σ for proper statistics.
    ivls = Float64[]
    for itraj in 1:N_ENSEMBLE
        local_t_last = NaN
        for i in 2:N_T_SDE
            isnan(x1_mat[i, itraj]) && break
            if x1_mat[i-1, itraj] < X1_THRESHOLD && x1_mat[i, itraj] >= X1_THRESHOLD
                !isnan(local_t_last) && push!(ivls, t_sde[i] - local_t_last)
                local_t_last = t_sde[i]
            end
        end
    end
    intervals_sde[iσ] = ivls
    spread = mean(std(x1_mat[.!any(isnan.(x1_mat), dims=2)[:], :], dims=2))
    tlog("    Mean ensemble spread (std x₁): $(round(spread, digits=4))")
end

# Deterministic inter-event intervals
intervals_det = Float64[]
let local_t_last = NaN
    for i in 2:length(t_det)
        if x_det[1, i-1] < X1_THRESHOLD && x_det[1, i] >= X1_THRESHOLD
            !isnan(local_t_last) && push!(intervals_det, t_det[i] - local_t_last)
            local_t_last = t_det[i]
        end
    end
end
tlog("  Deterministic: $(length(intervals_det)) events,  mean interval = $(round(mean(intervals_det), digits=2))")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
tlog("\n--- Plotting ---")

# Deterministic reference on the same time window
idx_start_det = findfirst(t_det .>= T_SDE_START)
x_det_sde_window = x_det[1, idx_start_det:idx_start_det+N_T_SDE-1]

plot_sde_ensemble(t_sde, x_det_sde_window,
    ensemble_x1,
    σ_VALS;
    outpath=joinpath(FIGURES_DIR, "fig3_sde_ensemble.png"))
tlog("  Saved fig3_sde_ensemble.png")

plot_recurrence_hist(intervals_det, intervals_sde, σ_VALS;
    outpath=joinpath(FIGURES_DIR, "fig3b_recurrence.png"))
tlog("  Saved fig3b_recurrence.png")

tlog("\n--- Generating 3D divergence plot ---")
# Start from the first attractor point (not [0.05,0,0] which is a transient IC).
# Three independent noise realisations from the same on-attractor IC diverge
# due to stochastic forcing, demonstrating the sensitivity of the SDE to noise.
u0_div = x_det[:, 1]
tspan_div = (T_SDE_START, T_SDE_START + 100.0)
p_div = make_params(; σ=0.01, ν=ν_RAD)

# Extract deterministic baseline for the exact same window
idx_start_det = findfirst(t_det .>= T_SDE_START)
idx_end_det   = findfirst(t_det .>= T_SDE_START + 100.0)
det_traj_3d = x_det[:, idx_start_det:idx_end_det]

trajs_3d = []
for i in 1:3
    prob_div = SDEProblem(ode!, sde_diffusion!, u0_div, tspan_div, p_div)
    sol_div = solve(prob_div, EulerHeun(); dt=0.1, saveat=0.1, verbose=false)
    push!(trajs_3d, Array(sol_div))
end
plot_sde_divergence_3d(trajs_3d, det_traj_3d; outpath=joinpath(FIGURES_DIR, "fig3c_divergence_3d.png"))
tlog("  Saved fig3c_divergence_3d.png")

idx_spread = findall(t -> 401 <= t <= 540, t_sde)
plot_sde_spread(t_sde[idx_spread], [mat[idx_spread, :] for mat in ensemble_x1], σ_VALS; outpath=joinpath(FIGURES_DIR, "fig3d_sde_spread.png"))
tlog("  Saved fig3d_sde_spread.png")

# ---------------------------------------------------------------------------
# Phase-plane push: forward distribution from a single attractor point
# ---------------------------------------------------------------------------
tlog("\n--- Phase-plane distribution push ---")

const N_PUSH = 500
const σ_PUSH = 0.01    # matches Gualandi et al. physical noise scale
const PUSH_SNAPSHOT_OFFSETS = [1.0, 20.0, 40.0, 60.0, 90.0]   # time offsets from u0
p_push = make_params(; σ=σ_PUSH, ν=ν_RAD)
tspan_push = (T_SDE_START, T_SDE_START + maximum(PUSH_SNAPSHOT_OFFSETS))
n_save_push = length(PUSH_SNAPSHOT_OFFSETS)
push_clouds = zeros(3, n_save_push, N_PUSH)

tlog("  Running $N_PUSH trajectories (σ=$σ_PUSH, $(Threads.nthreads()) threads)...")
Threads.@threads for itraj in 1:N_PUSH
    prob_push = SDEProblem(ode!, sde_diffusion!, u0_sde,
        tspan_push, p_push)
    # save_start=false: exclude t₀ so sol columns map 1:1 to PUSH_SNAPSHOT_OFFSETS
    sol_push = solve(prob_push, EulerHeun();
        dt=0.001, saveat=T_SDE_START .+ PUSH_SNAPSHOT_OFFSETS,
        save_start=false, verbose=false)
    n = min(size(sol_push, 2), n_save_push)
    push_clouds[:, 1:n, itraj] = Array(sol_push)[:, 1:n]
end

# Extract clouds at each snapshot time
snapshot_clouds = [push_clouds[:, i, :] for i in 1:n_save_push]

# Use full deterministic attractor as background
det_bg = x_det

plot_phase_plane_push(snapshot_clouds, PUSH_SNAPSHOT_OFFSETS, det_bg, u0_sde;
    outpath=joinpath(FIGURES_DIR, "fig3e_phase_push.png"))
tlog("  Saved fig3e_phase_push.png")

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
jldsave(joinpath(DATA_DIR, "sde_ensembles.jld2");
    t_sde,
    σ_vals=σ_VALS,
    ensemble_x1,
    intervals_det, intervals_sde,
    u0_sde)
tlog("  Saved sde_ensembles.jld2")

tlog("\n=== Section 2 complete ===")
close(_log_io)
