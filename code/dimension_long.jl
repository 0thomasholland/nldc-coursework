"""
Correlation dimension of the undamped attractor from long trajectories.

The pipeline fits over ε = 0.08–0.5, where the slope of log C is still changing. This
uses several long independent trajectories to reach ε = 2e-4, prints the local slope,
and fits over the range where it is level.

Usage, from code/:  julia --project --threads=auto dimension_long.jl [total time]
Default 4e6 time units, about a minute. Writes data/dimension_long.jld2 and .txt.
"""

using JLD2, Statistics, Printf, StaticArrays, DifferentialEquations
include("src/SpringSlider.jl")
using .SpringSlider
include("params.jl")

const T_TOTAL = length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 4e6
const N_SEG = 16
const T_SKIP = 500.0
const DT_SAMPLE = 1.0
const THEILER_TIME = 100.0         # longer than one cycle
const FIT = (5e-4, 1e-2)           # range over which the local slope is level
const ε_VALS = exp10.(range(log10(2e-4), 0.0; length=38))

function main()
    x = load(joinpath(@__DIR__, "data", "deterministic.jld2"))["x"]
    p = make_params(; ν=0.0)
    starts = round.(Int, LinRange(1, size(x, 2), N_SEG))
    segments = Vector{Vector{SVector{3,Float64}}}(undef, N_SEG)
    T = T_TOTAL / N_SEG
    Threads.@threads for a in 1:N_SEG
        # A tiny offset per segment: neighbouring starts lie on one orbit.
        u0 = SVector{3}(x[:, starts[a]]) .+ 1e-6a
        sol = solve(ODEProblem(ode_static, u0, (0.0, T_SKIP + T), p), Vern9();
            abstol=1e-9, reltol=1e-9, saveat=T_SKIP:DT_SAMPLE:T_SKIP+T, maxiters=10^9)
        sol.retcode == ReturnCode.Success || error("segment $a did not finish: $(sol.retcode)")
        segments[a] = sol.u
    end

    counts, pairs = correlation_counts(segments, ε_VALS; theiler=round(Int, THEILER_TIME / DT_SAMPLE))
    at(lo, hi) = findall(ε -> lo * 0.999 <= ε <= hi * 1.001, ε_VALS)
    out = open(joinpath(@__DIR__, "data", "dimension_long.txt"), "w")
    say(args...) = (println(args...); println(out, args...))
    say(@sprintf("%d trajectories, %.2g time units in all, Theiler window %.0f", N_SEG, T_TOTAL, THEILER_TIME))
    say("ε          pairs       local slope ± SE")
    slope = fill(NaN, length(ε_VALS)); se = copy(slope)
    for k in 2:length(ε_VALS)-1
        slope[k], se[k] = dimension_jackknife(ε_VALS, counts, pairs, k-1:k+1)
        say(@sprintf("%.3e  %.3e   %.3f ± %.3f", ε_VALS[k], sum(counts[k, :, :]), slope[k], se[k]))
    end
    say("\nFits")
    for (lo, hi) in (FIT, (FIT[1], 2e-3), (2e-3, FIT[2]), (1e-2, 1e-1), (0.076, 0.53))
        d, e = dimension_jackknife(ε_VALS, counts, pairs, at(lo, hi))
        say(@sprintf("  ε = %.0e to %.0e: d₂ = %.3f ± %.3f", lo, hi, d, e))
    end
    close(out)
    d₂, d₂_se = dimension_jackknife(ε_VALS, counts, pairs, at(FIT...))
    jldsave(joinpath(@__DIR__, "data", "dimension_long.jld2"); ε=ε_VALS, counts, pairs, slope, se, d₂, d₂_se, fit=FIT, T_total=T_TOTAL)
end

main()
