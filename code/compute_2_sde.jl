"""
Section 2: SDE ensemble analysis — divergence, recurrence, phase-plane push.

Requires: data/deterministic.jld2
Produces: data/sde_ensembles.jld2
"""

using DifferentialEquations, StochasticDiffEq
using JLD2, Statistics, ProgressMeter, Random

include("src/SpringSlider.jl");
using .SpringSlider;
include("params.jl")

const DATA_DIR = joinpath(@__DIR__, "data")

println("── Section 2: SDE Ensemble Analysis ──")

# Load deterministic trajectory
d = jldopen(joinpath(DATA_DIR, "deterministic.jld2"), "r")
t_det = d["t"];
x_det = d["x"];
close(d)

σ_VALS = [0.005, 0.01, 0.02]
u0_sde = x_det[:, 1]   # attractor point at t=400

t_sde = collect(range(T_SDE_START, T_SDE_END; step=0.1))
N_T_SDE = length(t_sde)

# 2a. Run ensembles
println("  Running SDE ensembles (t ∈ [$T_SDE_START, $T_SDE_END], N=$N_ENSEMBLE)...")
ensemble_x1 = Vector{Matrix{Float64}}(undef, length(σ_VALS))
intervals_sde = Vector{Vector{Float64}}(undef, length(σ_VALS))

for (iσ, σ) in enumerate(σ_VALS)
    p_sde = make_params(; σ, ν=ν_RAD)
    x1_mat = fill(NaN, N_T_SDE, N_ENSEMBLE)

    prog_sde = Progress(N_ENSEMBLE, 1, "  σ = $σ ... ")
    Threads.@threads for itraj in 1:N_ENSEMBLE
        rng_sde = Random.MersenneTwister(10_000 * iσ + itraj)
        prob = SDEProblem(ode!, sde_diffusion!, u0_sde, (T_SDE_START, T_SDE_END), p_sde)
        sol_e = solve(prob, EulerHeun(); dt=0.001, saveat=0.1, verbose=false, rng=rng_sde)  # dt small enough for SDE stability
        n = min(length(sol_e.t), N_T_SDE)
        x1_mat[1:n, itraj] = sol_e[1, 1:n]
        next!(prog_sde)
    end
    ensemble_x1[iσ] = x1_mat

    # Inter-event intervals pooled across ensemble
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
    intervals_sde[iσ] = ivls
end

# Deterministic inter-event intervals
intervals_det = Float64[]
let local_t_last = NaN
    for i in 2:length(t_det)
        if x_det[1, i-1] < X1_SLIP_THRESHOLD && x_det[1, i] >= X1_SLIP_THRESHOLD
            !isnan(local_t_last) && push!(intervals_det, t_det[i] - local_t_last)
            local_t_last = t_det[i]
        end
    end
end
println("  Deterministic: $(length(intervals_det)) events, mean interval = $(round(mean(intervals_det), digits=2))")

# 2b. 3D divergence trajectories
println("  Generating 3D divergence trajectories...")
tspan_div = (T_SDE_START, T_SDE_START + 100.0)
p_div = make_params(; σ=σ_SDE, ν=ν_RAD)
idx_start_det = findfirst(t_det .>= T_SDE_START)
idx_end_det = findfirst(t_det .>= T_SDE_START + 100.0)
det_traj_3d = x_det[:, idx_start_det:idx_end_det]

trajs_3d = []
for i in 1:3
    rng_div = Random.MersenneTwister(20_000 + i)
    prob_div = SDEProblem(ode!, sde_diffusion!, u0_sde, tspan_div, p_div)
    sol_div = solve(prob_div, EulerHeun(); dt=0.1, saveat=0.1, verbose=false, rng=rng_div)
    push!(trajs_3d, Array(sol_div))
end

# 2c. Phase-plane push
println("  Phase-plane distribution push...")
PUSH_SNAPSHOT_OFFSETS = [1.0, 20.0, 40.0, 60.0, 90.0]
p_push = make_params(; σ=σ_SDE, ν=ν_RAD)
tspan_push = (T_SDE_START, T_SDE_START + maximum(PUSH_SNAPSHOT_OFFSETS))
n_save_push = length(PUSH_SNAPSHOT_OFFSETS)
push_clouds = zeros(3, n_save_push, 500)

prog_push = Progress(500, 1, "  Pushing clouds: ")
Threads.@threads for itraj in 1:500
    rng_push = Random.MersenneTwister(30_000 + itraj)
    prob_push = SDEProblem(ode!, sde_diffusion!, u0_sde, tspan_push, p_push)
    sol_push = solve(prob_push, EulerHeun();
        dt=0.001, saveat=T_SDE_START .+ PUSH_SNAPSHOT_OFFSETS,
        save_start=false, verbose=false, rng=rng_push)
    n = min(size(sol_push, 2), n_save_push)
    push_clouds[:, 1:n, itraj] = Array(sol_push)[:, 1:n]
    next!(prog_push)
end
snapshot_clouds = [push_clouds[:, i, :] for i in 1:n_save_push]

# 2d. Save
jldsave(joinpath(DATA_DIR, "sde_ensembles.jld2");
    t_sde, σ_vals=σ_VALS, ensemble_x1,
    intervals_det, intervals_sde, u0_sde,
    trajs_3d, det_traj_3d,
    snapshot_clouds, PUSH_SNAPSHOT_OFFSETS)
println("  Saved sde_ensembles.jld2")
