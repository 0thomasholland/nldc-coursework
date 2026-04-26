"""
Profile correlation_dimension() with a small subsample and short trajectory.

Production: n_subsample=5000, n_ε=40 → ~12.5M pair distances
Profile:    n_subsample=500,  n_ε=20 → ~125k pair distances  (100× faster)

Usage (from code/ directory):
  julia --project=. --threads=auto profiling/profile_correlation_dim.jl
"""

using Profile, ProfileCanvas, ProfileSVG, BenchmarkTools
using DifferentialEquations, LinearAlgebra

include(joinpath(@__DIR__, "..", "src", "SpringSlider.jl"))
using .SpringSlider
include(joinpath(@__DIR__, "..", "params.jl"))

# ── Reduced parameters ────────────────────────────────────────────────────────
const T_END_PROF       = 2000.0
const N_SUBSAMPLE_PROF = 500
const N_EPS_PROF       = 20
const OUT_DIR = joinpath(@__DIR__, "output")

mkpath(OUT_DIR)

println("=== profile_correlation_dim.jl ===")
println("n_subsample: $N_SUBSAMPLE_PROF  (production: 5000)")
println("n_ε: $N_EPS_PROF  (production: 40)")
println("trajectory T: $T_END_PROF  (production: 50000)")
println("threads: $(Threads.nthreads())")
println()

# ── Short ODE trajectory ──────────────────────────────────────────────────────
println("Generating trajectory (T=$T_END_PROF)...")
p = make_params()
sol = solve(ODEProblem(ode!, float.(u0), (0.0, T_END_PROF), p),
    Vern9(); abstol=ABSTOL_TRAJ, reltol=RELTOL_TRAJ, saveat=DT_SAVE, verbose=false)
idx_post = findfirst(sol.t .>= T_TRANSIENT)
x_det = Array(sol)[:, idx_post:end]
traj = x_det'   # n×3 matrix

# ε range spanning inter-point distances
rng_idx = 1:50:size(x_det, 2)
dists_sample = [norm(x_det[:, i] - x_det[:, j])
                for i in rng_idx, j in rng_idx if i != j]
d_max = maximum(dists_sample)
ε_vals = exp10.(range(-2.0, log10(d_max * 1.2), N_EPS_PROF))

T_W = theiler_window(x_det[1, :])
println("Theiler window: $T_W samples")
println("ε range: $(round(ε_vals[1], sigdigits=3)) – $(round(ε_vals[end], sigdigits=3))")
println()

# ── Warmup ────────────────────────────────────────────────────────────────────
println("Warmup...")
correlation_dimension(traj, ε_vals; theiler=T_W, n_subsample=N_SUBSAMPLE_PROF)

# ── Benchmark ─────────────────────────────────────────────────────────────────
println("\nBenchmarking (5 samples)...")
bench = @benchmark correlation_dimension($traj, $ε_vals;
    theiler=$T_W, n_subsample=$N_SUBSAMPLE_PROF) samples=5 evals=1
display(bench)
println()

# ── Profile ───────────────────────────────────────────────────────────────────
println("Profiling (5 iterations)...")
Profile.clear()
Profile.init(n=10^7, delay=0.001)
@profile for _ in 1:5
    correlation_dimension(traj, ε_vals; theiler=T_W, n_subsample=N_SUBSAMPLE_PROF)
end

# ── Save outputs ──────────────────────────────────────────────────────────────
html_path = joinpath(OUT_DIR, "correlation_dim.html")
svg_path  = joinpath(OUT_DIR, "correlation_dim.svg")

ProfileCanvas.html_file(html_path)
ProfileSVG.save(svg_path; maxdepth=100)

println("Saved:")
println("  Interactive: $html_path")
println("  Static SVG:  $svg_path")
