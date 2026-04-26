"""
Profile predict_step!() and smooth_step_rts!() with a coarse grid.

Production: N_GRID=50 → 125,000 grid points, each an ODE solve (~minutes per call)
Profile:    N_GRID=15 → 3,375 grid points  (37× fewer ODE solves, ~10–30s per call)

Usage (from code/ directory):
  julia --project=. --threads=auto profiling/profile_predict_step.jl
"""

using Profile, ProfileCanvas, ProfileSVG, BenchmarkTools
using DifferentialEquations

include(joinpath(@__DIR__, "..", "src", "SpringSlider.jl"))
using .SpringSlider
include(joinpath(@__DIR__, "..", "params.jl"))

# ── Reduced parameters ────────────────────────────────────────────────────────
const N_GRID_PROF = 15     # 15³ = 3375 points  (production: 50³ = 125000)
const DT_OBS_PROF = 1.0
const OUT_DIR = joinpath(@__DIR__, "output")

mkpath(OUT_DIR)

println("=== profile_predict_step.jl ===")
println("N_GRID: $N_GRID_PROF  (production: 50)")
println("Grid points: $(N_GRID_PROF^3)  (production: $(50^3))")
println("dt_obs: $DT_OBS_PROF")
println("threads: $(Threads.nthreads())")
println()

# ── Setup: short trajectory to define grid bounds ─────────────────────────────
println("Generating attractor sample (T=2000)...")
p_sys = make_params()
sol = solve(ODEProblem(ode!, float.(u0), (0.0, 2000.0), p_sys),
    Vern9(); abstol=ABSTOL_TRAJ, reltol=RELTOL_TRAJ, saveat=DT_SAVE, verbose=false)
idx_post = findfirst(sol.t .>= T_TRANSIENT)
x_det = Array(sol)[:, idx_post:end]
traj = x_det'   # n×3

x1_nodes, x2_nodes, x3_nodes, _ = make_grid(traj; n_per_axis=N_GRID_PROF, margin=GRID_MARGIN)
println("Grid: $(length(x1_nodes))×$(length(x2_nodes))×$(length(x3_nodes)) nodes")

# Initial PDF: Gaussian prior centred on attractor mean
μ_prior = vec(mean(x_det, dims=2))
p_prior  = gaussian_prior(x1_nodes, x2_nodes, x3_nodes, μ_prior, σ_PRIOR)
p_new    = similar(p_prior)

# For smooth_step_rts! we need p_f, p_p, p_s arrays
p_f   = copy(p_prior)
p_p   = copy(p_prior)
p_s   = similar(p_prior)

println()

# ═══════════════════════════════════════════════════════════════════════════════
# predict_step!
# ═══════════════════════════════════════════════════════════════════════════════
println("--- predict_step! ---")

println("Warmup...")
predict_step!(p_new, p_prior, x1_nodes, x2_nodes, x3_nodes,
    p_sys, DT_OBS_PROF; abstol=ABSTOL_DA, reltol=RELTOL_DA)

println("Benchmarking (3 samples)...")
bench_pred = @benchmark predict_step!($p_new, $p_prior, $x1_nodes, $x2_nodes, $x3_nodes,
    $p_sys, $DT_OBS_PROF; abstol=$ABSTOL_DA, reltol=$RELTOL_DA) samples=3 evals=1
display(bench_pred)
println()

println("Profiling (3 iterations)...")
Profile.clear()
Profile.init(n=10^7, delay=0.001)
@profile for _ in 1:3
    predict_step!(p_new, p_prior, x1_nodes, x2_nodes, x3_nodes,
        p_sys, DT_OBS_PROF; abstol=ABSTOL_DA, reltol=RELTOL_DA)
end

html_path = joinpath(OUT_DIR, "predict_step.html")
svg_path  = joinpath(OUT_DIR, "predict_step.svg")
ProfileCanvas.html_file(html_path)
ProfileSVG.save(svg_path; maxdepth=100)
println("Saved:")
println("  Interactive: $html_path")
println("  Static SVG:  $svg_path")
println()

# ═══════════════════════════════════════════════════════════════════════════════
# smooth_step_rts!
# ═══════════════════════════════════════════════════════════════════════════════
println("--- smooth_step_rts! ---")

# p_p (prediction) = result of one predict_step from p_f
predict_step!(p_p, p_f, x1_nodes, x2_nodes, x3_nodes,
    p_sys, DT_OBS_PROF; abstol=ABSTOL_DA, reltol=RELTOL_DA)
# p_s (smoother posterior at next step) = same as p_p for warmup
p_s .= p_p

println("Warmup...")
smooth_step_rts!(p_s, p_f, p_p, p_s, x1_nodes, x2_nodes, x3_nodes,
    p_sys, DT_OBS_PROF; abstol=ABSTOL_DA, reltol=RELTOL_DA)

println("Benchmarking (3 samples)...")
bench_smo = @benchmark smooth_step_rts!($p_s, $p_f, $p_p, $p_s, $x1_nodes, $x2_nodes, $x3_nodes,
    $p_sys, $DT_OBS_PROF; abstol=$ABSTOL_DA, reltol=$RELTOL_DA) samples=3 evals=1
display(bench_smo)
println()

println("Profiling (3 iterations)...")
Profile.clear()
Profile.init(n=10^7, delay=0.001)
@profile for _ in 1:3
    smooth_step_rts!(p_s, p_f, p_p, p_s, x1_nodes, x2_nodes, x3_nodes,
        p_sys, DT_OBS_PROF; abstol=ABSTOL_DA, reltol=RELTOL_DA)
end

html_path2 = joinpath(OUT_DIR, "smooth_step_rts.html")
svg_path2  = joinpath(OUT_DIR, "smooth_step_rts.svg")
ProfileCanvas.html_file(html_path2)
ProfileSVG.save(svg_path2; maxdepth=100)
println("Saved:")
println("  Interactive: $html_path2")
println("  Static SVG:  $svg_path2")
