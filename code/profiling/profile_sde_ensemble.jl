"""
Profile run_sde_ensemble() and run_push_clouds() with small ensembles.

Production: N_ENSEMBLE=200 × 3 σ values × 400 time units
Profile:    N_ENSEMBLE=20  × 1 σ value  × 50  time units  (~240× faster)

Usage (from code/ directory):
  julia --project=. --threads=auto profiling/profile_sde_ensemble.jl
"""

using Profile, ProfileCanvas, ProfileSVG, BenchmarkTools
using DifferentialEquations, StochasticDiffEq, Random

include(joinpath(@__DIR__, "..", "src", "SpringSlider.jl"))
using .SpringSlider
include(joinpath(@__DIR__, "..", "params.jl"))

# ── Reduced parameters ────────────────────────────────────────────────────────
const N_ENSEMBLE_PROF    = 20
const T_START_PROF       = 0.0
const T_END_PROF         = 50.0
const SIGMA_PROF         = 0.01          # single σ value (production uses 3)
const N_PUSH_CLOUD_PROF  = 30
const PUSH_OFFSETS_PROF  = [1.0, 20.0]  # subset of snapshot offsets
const OUT_DIR = joinpath(@__DIR__, "output")

mkpath(OUT_DIR)

println("=== profile_sde_ensemble.jl ===")
println("N_ENSEMBLE: $N_ENSEMBLE_PROF  (production: 200)")
println("σ: $SIGMA_PROF  (production: 3 values)")
println("time window: [$T_START_PROF, $T_END_PROF]  (production: [400, 800])")
println("threads: $(Threads.nthreads())")
println()

# ── Setup ─────────────────────────────────────────────────────────────────────
u0_sde = float.(u0)
t_sde_prof = collect(range(T_START_PROF, T_END_PROF; step=DT_SAVE))
N_T = length(t_sde_prof)

# ═══════════════════════════════════════════════════════════════════════════════
# SDE ensemble (run_sde_ensemble equivalent)
# ═══════════════════════════════════════════════════════════════════════════════
println("--- SDE ensemble ---")

function run_sde_ensemble_prof(diffusion_fn!, seed_base)
    p_sde = make_params(; σ=SIGMA_PROF, ν=ν_RAD)
    x1_mat = fill(NaN, N_T, N_ENSEMBLE_PROF)
    Threads.@threads for itraj in 1:N_ENSEMBLE_PROF
        rng_sde = Random.MersenneTwister(seed_base + itraj)
        prob = SDEProblem(ode!, diffusion_fn!, u0_sde, (T_START_PROF, T_END_PROF), p_sde)
        sol_e = solve(prob, EulerHeun(); dt=DT_SDE_FINE, saveat=DT_SAVE, verbose=false, rng=rng_sde)
        n = min(length(sol_e.t), N_T)
        x1_mat[1:n, itraj] = sol_e[1, 1:n]
    end
    return x1_mat
end

println("Warmup...")
run_sde_ensemble_prof(sde_diffusion!, 1000)

println("Benchmarking (5 samples)...")
bench_ens = @benchmark run_sde_ensemble_prof(sde_diffusion!, 1000) samples=5 evals=1
display(bench_ens)
println()

println("Profiling (5 iterations)...")
Profile.clear()
Profile.init(n=10^7, delay=0.001)
@profile for _ in 1:5
    run_sde_ensemble_prof(sde_diffusion!, 1000)
end

html_path = joinpath(OUT_DIR, "sde_ensemble.html")
svg_path  = joinpath(OUT_DIR, "sde_ensemble.svg")
ProfileCanvas.html_file(html_path)
ProfileSVG.save(svg_path; maxdepth=100)
println("Saved:")
println("  Interactive: $html_path")
println("  Static SVG:  $svg_path")
println()

# ═══════════════════════════════════════════════════════════════════════════════
# Push clouds (run_push_clouds equivalent)
# ═══════════════════════════════════════════════════════════════════════════════
println("--- SDE push clouds ---")

tspan_push_prof = (T_START_PROF, T_START_PROF + maximum(PUSH_OFFSETS_PROF))
n_snap_prof = length(PUSH_OFFSETS_PROF)

function run_push_clouds_prof(diffusion_fn!, seed_base, p_params)
    clouds = zeros(3, n_snap_prof, N_PUSH_CLOUD_PROF)
    Threads.@threads for itraj in 1:N_PUSH_CLOUD_PROF
        rng_push = Random.MersenneTwister(seed_base + itraj)
        prob = SDEProblem(ode!, diffusion_fn!, u0_sde, tspan_push_prof, p_params)
        sol_push = solve(prob, EulerHeun();
            dt=DT_SDE_FINE, saveat=T_START_PROF .+ PUSH_OFFSETS_PROF,
            save_start=false, verbose=false, rng=rng_push)
        n = min(size(sol_push, 2), n_snap_prof)
        clouds[:, 1:n, itraj] = Array(sol_push)[:, 1:n]
    end
    return [clouds[:, i, :] for i in 1:n_snap_prof]
end

p_push_prof = make_params(; σ=SIGMA_PROF, ν=ν_RAD)

println("Warmup...")
run_push_clouds_prof(sde_diffusion!, 5000, p_push_prof)

println("Benchmarking (5 samples)...")
bench_push = @benchmark run_push_clouds_prof(sde_diffusion!, 5000, $p_push_prof) samples=5 evals=1
display(bench_push)
println()

println("Profiling (5 iterations)...")
Profile.clear()
Profile.init(n=10^7, delay=0.001)
@profile for _ in 1:5
    run_push_clouds_prof(sde_diffusion!, 5000, p_push_prof)
end

html_path2 = joinpath(OUT_DIR, "sde_push_clouds.html")
svg_path2  = joinpath(OUT_DIR, "sde_push_clouds.svg")
ProfileCanvas.html_file(html_path2)
ProfileSVG.save(svg_path2; maxdepth=100)
println("Saved:")
println("  Interactive: $html_path2")
println("  Static SVG:  $svg_path2")
