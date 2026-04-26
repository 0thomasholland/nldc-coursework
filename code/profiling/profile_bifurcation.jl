"""
Profile the bifurcation κ′ sweep with a small number of parameter values.

Production: N_KAPPA=1000, T_BIF_END=3000 → ~1000 ODE integrations to T=3000 each
Profile:    N_KAPPA=50,   T_BIF_END=400  → 50 integrations to T=400 (~140× faster)

Usage (from code/ directory):
  julia --project=. --threads=auto profiling/profile_bifurcation.jl
"""

using Profile, ProfileCanvas, ProfileSVG, BenchmarkTools
using DifferentialEquations, ProgressMeter

include(joinpath(@__DIR__, "..", "src", "SpringSlider.jl"))
using .SpringSlider
include(joinpath(@__DIR__, "..", "params.jl"))

# ── Reduced parameters ────────────────────────────────────────────────────────
const N_KAPPA_PROF       = 50
const T_BIF_END_PROF     = 400.0
const T_BIF_TRANSIENT_PROF = 100.0
const OUT_DIR = joinpath(@__DIR__, "output")

mkpath(OUT_DIR)

println("=== profile_bifurcation.jl ===")
println("N_KAPPA: $N_KAPPA_PROF  (production: $N_KAPPA)")
println("T_BIF_END: $T_BIF_END_PROF  (production: $T_BIF_END)")
println("T_BIF_TRANSIENT: $T_BIF_TRANSIENT_PROF  (production: $T_BIF_TRANSIENT)")
println("threads: $(Threads.nthreads())")
println()

# ── Core sweep function (mirrors compute.jl lines 739–753) ────────────────────
function run_bifurcation(kappa_prime_vals, T_end, T_transient)
    N = length(kappa_prime_vals)
    maxima_by_kappa = Vector{Vector{Float64}}(undef, N)
    Threads.@threads for idx in 1:N
        κp = kappa_prime_vals[idx]
        p_bif = make_params(; κ_prime=κp)
        prob = ODEProblem(ode!, float.(u0), (0.0, T_end), p_bif)
        sol_bif = solve(prob, Vern9();
            abstol=ABSTOL_DA, reltol=RELTOL_DA,
            saveat=DT_BIF_SAVE, verbose=false)
        post_idx = findfirst(sol_bif.t .>= T_transient)
        if isnothing(post_idx)
            maxima_by_kappa[idx] = Float64[]
        else
            x1_post = [u_bif[1] for u_bif in sol_bif.u[post_idx:end]]
            maxima_by_kappa[idx] = find_local_maxima(x1_post)
        end
    end
    return maxima_by_kappa
end

kappa_vals_prof = collect(LinRange(KAPPA_LO, KAPPA_HI, N_KAPPA_PROF))

# ── Warmup ────────────────────────────────────────────────────────────────────
println("Warmup...")
run_bifurcation(kappa_vals_prof, T_BIF_END_PROF, T_BIF_TRANSIENT_PROF)

# ── Benchmark ─────────────────────────────────────────────────────────────────
println("Benchmarking (5 samples)...")
bench = @benchmark run_bifurcation($kappa_vals_prof, $T_BIF_END_PROF, $T_BIF_TRANSIENT_PROF) samples=5 evals=1
display(bench)
println()

# ── Profile ───────────────────────────────────────────────────────────────────
println("Profiling (5 iterations)...")
Profile.clear()
Profile.init(n=10^7, delay=0.001)
@profile for _ in 1:5
    run_bifurcation(kappa_vals_prof, T_BIF_END_PROF, T_BIF_TRANSIENT_PROF)
end

# ── Save outputs ──────────────────────────────────────────────────────────────
html_path = joinpath(OUT_DIR, "bifurcation.html")
svg_path  = joinpath(OUT_DIR, "bifurcation.svg")

ProfileCanvas.html_file(html_path)
ProfileSVG.save(svg_path; maxdepth=100)

println("Saved:")
println("  Interactive: $html_path")
println("  Static SVG:  $svg_path")
