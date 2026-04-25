"""
Recompute correlation dimension only, loading trajectory from deterministic.jld2.

Usage:  julia --project --threads=auto recompute_corrdim.jl
"""

using JLD2, LinearAlgebra

include("src/SpringSlider.jl")
using .SpringSlider
include("params.jl")

const DATA_DIR = joinpath(@__DIR__, "data")

println("Loading trajectory from deterministic.jld2...")
det = load(joinpath(DATA_DIR, "deterministic.jld2"))
x_det = det["x"]   # 3 × N matrix

traj = x_det'      # N × 3
println("  Trajectory: $(size(traj, 1)) points")

T_theiler = theiler_window(x_det[1, :])
println("  Theiler window: $T_theiler")

rng_idx = 1:100:size(x_det, 2)
dists_sample = [norm(x_det[:, i] - x_det[:, j]) for i in rng_idx, j in rng_idx if i != j]
d_max = maximum(dists_sample)
ε_vals = exp10.(range(log10(d_max * 0.001), log10(d_max * 1.0), length=40))

println("\nMain correlation dimension estimates...")
d₂_tw, logC_tw, logε_tw, slope_region_tw, local_slope_tw =
    correlation_dimension(traj, ε_vals; theiler=T_theiler)
d₂_no, logC_no, logε_no, slope_region_no, local_slope_no =
    correlation_dimension(traj, ε_vals; theiler=0)
println("  d₂ = $(round(d₂_tw, digits=4)) (Theiler=$T_theiler), $(round(d₂_no, digits=4)) (no Theiler)")

println("\nN-convergence sweep...")
n_full = size(traj, 1)
# Log-spaced from 500 to full N, ~12 points
n_subsample_vals = unique(vcat(
    round.(Int, exp10.(range(log10(500), log10(n_full), length=12))),
    n_full
))
d₂_by_N = Float64[]
time_by_N = Float64[]
for N in n_subsample_vals
    t0 = time()
    d₂_N, _, _, _, _ = correlation_dimension(traj, ε_vals; theiler=T_theiler, n_subsample=N)
    push!(d₂_by_N, d₂_N)
    push!(time_by_N, time() - t0)
    println("  N=$N: d₂=$(round(d₂_N, digits=4))  ($(round(time_by_N[end], digits=1))s)")
end
println("N convergence: $(join(["N=$(n_subsample_vals[i]) → d₂=$(round(d₂_by_N[i],digits=4))" for i in eachindex(n_subsample_vals)], ",  "))")

println("\nPatching deterministic.jld2...")
jldopen(joinpath(DATA_DIR, "deterministic.jld2"), "r+") do f
    for key in ["d₂_tw", "d₂_no", "T_theiler",
                "logC_tw", "logε_tw", "logC_no", "logε_no",
                "slope_region_tw", "slope_region_no",
                "local_slope_tw", "local_slope_no",
                "d₂_by_N", "n_subsample_vals", "time_by_N"]
        haskey(f, key) && delete!(f, key)
    end
    f["d₂_tw"]           = d₂_tw
    f["d₂_no"]           = d₂_no
    f["T_theiler"]        = T_theiler
    f["logC_tw"]          = logC_tw
    f["logε_tw"]          = logε_tw
    f["logC_no"]          = logC_no
    f["logε_no"]          = logε_no
    f["slope_region_tw"]  = slope_region_tw
    f["slope_region_no"]  = slope_region_no
    f["local_slope_tw"]   = local_slope_tw
    f["local_slope_no"]   = local_slope_no
    f["d₂_by_N"]          = d₂_by_N
    f["n_subsample_vals"] = n_subsample_vals
    f["time_by_N"]        = time_by_N
end
println("Done. deterministic.jld2 updated.")
