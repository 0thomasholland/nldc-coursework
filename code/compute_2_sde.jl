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

# Helper: run ensemble for a given diffusion function
function run_sde_ensemble(diffusion_fn!, label, seed_base; σ_vals=σ_VALS)
    println("  Running $label ensembles (t ∈ [$T_SDE_START, $T_SDE_END], N=$N_ENSEMBLE)...")
    ens_x1 = Vector{Matrix{Float64}}(undef, length(σ_vals))
    ivls_all = Vector{Vector{Float64}}(undef, length(σ_vals))

    for (iσ, σ) in enumerate(σ_vals)
        p_sde = make_params(; σ, ν=ν_RAD)
        x1_mat = fill(NaN, N_T_SDE, N_ENSEMBLE)

        prog_sde = Progress(N_ENSEMBLE, 1, "  $label σ = $σ ... ")
        Threads.@threads for itraj in 1:N_ENSEMBLE
            rng_sde = Random.MersenneTwister(seed_base * iσ + itraj)
            prob = SDEProblem(ode!, diffusion_fn!, u0_sde, (T_SDE_START, T_SDE_END), p_sde)
            sol_e = solve(prob, EulerHeun(); dt=0.001, saveat=0.1, verbose=false, rng=rng_sde)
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

# 2a. Run ensembles — noise on x₁
ensemble_x1, intervals_sde = run_sde_ensemble(sde_diffusion!, "SDE(x₁)", RNG_SEED_SDE_ANALYSIS_BASE)

# 2a′. Run ensembles — noise on x₂, x₃ (same amplitude ratio as x₁ case; σ_SDE_X23/σ_SDE = 1)
σ_VALS_X23 = σ_VALS .* (σ_SDE_X23 / σ_SDE)   # currently σ_SDE_X23 == σ_SDE → σ_VALS_X23 == σ_VALS
ensemble_x1_x23, intervals_sde_x23 = run_sde_ensemble(sde_diffusion_x23!, "SDE(x₂x₃)", RNG_SEED_SDE_ANALYSIS_BASE + 50_000; σ_vals=σ_VALS_X23)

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

# Ensemble spread stats (time-mean of cross-ensemble σ(x₁), per noise level)
for (label, ens, σ_vals_ens) in [("SDE(x₁)", ensemble_x1, σ_VALS), ("SDE(x₂x₃)", ensemble_x1_x23, σ_VALS_X23)]
    parts = join(["σ=$(σ_vals_ens[iσ]): σ̄(x₁)=$(round(mean(filter(!isnan, std(ens[iσ], dims=2))), digits=3))" for iσ in eachindex(σ_vals_ens)], ",  ")
    println("  $label spread — $parts")
end

# 2b. 3D divergence trajectories
println("  Generating 3D divergence trajectories...")
tspan_div = (T_SDE_START, T_SDE_START + 100.0)
p_div = make_params(; σ=σ_SDE, ν=ν_RAD)
idx_start_det = findfirst(t_det .>= T_SDE_START)
idx_end_det = findfirst(t_det .>= T_SDE_START + 100.0)
det_traj_3d = x_det[:, idx_start_det:idx_end_det]

trajs_3d = []
for i in 1:3
    rng_div = Random.MersenneTwister(RNG_SEED_SDE_DIVERGENCE_BASE + i)
    prob_div = SDEProblem(ode!, sde_diffusion!, u0_sde, tspan_div, p_div)
    sol_div = solve(prob_div, EulerHeun(); dt=0.1, saveat=0.1, verbose=false, rng=rng_div)
    push!(trajs_3d, Array(sol_div))
end

p_div_x23 = make_params(; σ=σ_SDE_X23, ν=ν_RAD)
trajs_3d_x23 = []
for i in 1:3
    rng_div = Random.MersenneTwister(RNG_SEED_SDE_DIVERGENCE_BASE + 1000 + i)
    prob_div = SDEProblem(ode!, sde_diffusion_x23!, u0_sde, tspan_div, p_div_x23)
    sol_div = solve(prob_div, EulerHeun(); dt=0.1, saveat=0.1, verbose=false, rng=rng_div)
    push!(trajs_3d_x23, Array(sol_div))
end

# 2c. Phase-plane push
PUSH_SNAPSHOT_OFFSETS = [1.0, 20.0, 40.0, 60.0, 90.0]
p_push = make_params(; σ=σ_SDE, ν=ν_RAD)
tspan_push = (T_SDE_START, T_SDE_START + maximum(PUSH_SNAPSHOT_OFFSETS))
n_save_push = length(PUSH_SNAPSHOT_OFFSETS)

function run_push_clouds(diffusion_fn!, label, seed_base, p_params)
    println("  Phase-plane push ($label)...")
    clouds = zeros(3, n_save_push, 500)
    prog = Progress(500, 1, "  Pushing clouds ($label): ")
    Threads.@threads for itraj in 1:500
        rng_push = Random.MersenneTwister(seed_base + itraj)
        prob_push = SDEProblem(ode!, diffusion_fn!, u0_sde, tspan_push, p_params)
        sol_push = solve(prob_push, EulerHeun();
            dt=0.001, saveat=T_SDE_START .+ PUSH_SNAPSHOT_OFFSETS,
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

# 2d. Save
jldsave(joinpath(DATA_DIR, "sde_ensembles.jld2");
    t_sde, σ_vals=σ_VALS, ensemble_x1,
    intervals_det, intervals_sde, u0_sde,
    trajs_3d, det_traj_3d,
    snapshot_clouds, PUSH_SNAPSHOT_OFFSETS,
    ensemble_x1_x23, intervals_sde_x23,
    trajs_3d_x23, snapshot_clouds_x23)
println("  Saved sde_ensembles.jld2")
