"""
Section 6: Bifurcation diagram — κ′ sweep with local maxima detection.

Produces: data/bifurcation.jld2
"""

using DifferentialEquations
using JLD2
using ProgressMeter

include("src/SpringSlider.jl");
using .SpringSlider;
include("params.jl")

const DATA_DIR = joinpath(@__DIR__, "data")
mkpath(DATA_DIR)

println("── Section 6: Bifurcation Diagram ──")

kappa_prime_vals = LinRange(KAPPA_LO, KAPPA_HI, N_KAPPA)
println("  κ′ sweep: $KAPPA_LO → $KAPPA_HI, N = $N_KAPPA")

maxima_by_kappa = Vector{Vector{Float64}}(undef, N_KAPPA)

println("  Running sweep (threaded)...")
prog_bif = Progress(N_KAPPA, 1, "  Bifurcation: ")
Threads.@threads for idx in 1:N_KAPPA
    κp = kappa_prime_vals[idx]
    p_bif = make_params(; κ_prime=κp)
    prob = ODEProblem(ode!, float.(u0), (0.0, 3000.0), p_bif)
    sol_bif = solve(prob, Vern9(); abstol=1e-8, reltol=1e-8, saveat=0.05, verbose=false)
    post_idx = findfirst(sol_bif.t .>= 1000.0)
    if isnothing(post_idx)
        maxima_by_kappa[idx] = Float64[]
    else
        x1_post = [u_bif[1] for u_bif in sol_bif.u[post_idx:end]]
        maxima_by_kappa[idx] = find_local_maxima(x1_post)
    end
    next!(prog_bif)
end
println("  Sweep complete. κ′ values with ≥1 maximum: $(count(m -> !isempty(m), maxima_by_kappa))")

jldsave(joinpath(DATA_DIR, "bifurcation.jld2");
    kappa_prime_vals=collect(kappa_prime_vals), maxima_by_kappa)
println("  Saved bifurcation.jld2")
