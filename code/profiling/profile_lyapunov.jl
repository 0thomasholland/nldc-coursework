"""
Profile lyapunov_spectrum() with a reduced time span.

Production: tspan=(0, 4000), ~4000 ODE solves, ~several minutes
Profile:    tspan=(0, 500),  ~500 ODE solves, ~10–30 seconds

Usage (from code/ directory):
  julia --project=. --threads=auto profiling/profile_lyapunov.jl
"""

using Profile, ProfileCanvas, ProfileSVG, BenchmarkTools
using DifferentialEquations

# Load the SpringSlider module from the parent project
include(joinpath(@__DIR__, "..", "src", "SpringSlider.jl"))
using .SpringSlider
include(joinpath(@__DIR__, "..", "params.jl"))

# ── Reduced parameters ────────────────────────────────────────────────────────
const TSPAN_PROF   = (0.0, 500.0)
const TRANSIENT_PROF = 100.0
const DT_REORTHO_PROF = 1.0
const U0_PROF = [0.05, 0.0, 0.0]
const OUT_DIR = joinpath(@__DIR__, "output")

mkpath(OUT_DIR)

p = make_params()

println("=== profile_lyapunov.jl ===")
println("tspan: $TSPAN_PROF  (production: (0, 4000))")
println("transient: $TRANSIENT_PROF  (production: 400)")
println("threads: $(Threads.nthreads())")
println()

# ── Warmup (trigger JIT) ──────────────────────────────────────────────────────
println("Warmup...")
lyapunov_spectrum(p; tspan=TSPAN_PROF, u0=U0_PROF,
    dt_reortho=DT_REORTHO_PROF, transient=TRANSIENT_PROF,
    abstol=ABSTOL_TRAJ, reltol=RELTOL_TRAJ)

# ── Benchmark ─────────────────────────────────────────────────────────────────
println("\nBenchmarking (5 samples)...")
bench = @benchmark lyapunov_spectrum($p;
    tspan=$TSPAN_PROF, u0=$U0_PROF,
    dt_reortho=$DT_REORTHO_PROF, transient=$TRANSIENT_PROF,
    abstol=$ABSTOL_TRAJ, reltol=$RELTOL_TRAJ) samples=5 evals=1
display(bench)
println()

# ── Profile ───────────────────────────────────────────────────────────────────
println("Profiling (3 iterations)...")
Profile.clear()
Profile.init(n=10^7, delay=0.001)
@profile for _ in 1:3
    lyapunov_spectrum(p; tspan=TSPAN_PROF, u0=U0_PROF,
        dt_reortho=DT_REORTHO_PROF, transient=TRANSIENT_PROF,
        abstol=ABSTOL_TRAJ, reltol=RELTOL_TRAJ)
end

# ── Save outputs ──────────────────────────────────────────────────────────────
html_path = joinpath(OUT_DIR, "lyapunov.html")
svg_path  = joinpath(OUT_DIR, "lyapunov.svg")

ProfileCanvas.html_file(html_path)
ProfileSVG.save(svg_path; maxdepth=100)

println("Saved:")
println("  Interactive: $html_path")
println("  Static SVG:  $svg_path")
