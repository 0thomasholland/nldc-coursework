"""
Unified compute driver — runs all 7 stages in a single Julia process.

Eliminates repeated startup/compilation overhead from running each stage
as a separate `julia` invocation. Stages run sequentially since they share
global scope; the main win is paying package-loading cost once.

Usage:  julia --project --threads=auto scripts/compute_all.jl
"""

using DifferentialEquations, StochasticDiffEq
using Interpolations
using JLD2, Statistics, LinearAlgebra, Random, Dates
using ProgressMeter

include("../src/SpringSlider.jl");
using .SpringSlider;
include("../params.jl")

const DATA_DIR = joinpath(@__DIR__, "../data")
mkpath(DATA_DIR)

# Remove stale sentinel files
rm(joinpath(DATA_DIR, ".done"); force=true)
rm(joinpath(DATA_DIR, ".failed"); force=true)

# Logging: tee output to terminal + file
const _log_io = open(joinpath(DATA_DIR, "compute_log.txt"), "w")
tlog(args...) = (println(args...); println(_log_io, args...); flush(_log_io))

tlog("=== Unified Compute Pipeline ===\n")
tlog("Started: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))")
tlog("Threads: $(Threads.nthreads())\n")

try
    tlog("[1/7] Deterministic analysis")
    include("../stages/stage_1.jl")

    tlog("\n[2/7] SDE ensemble")
    include("../stages/stage_2.jl")

    tlog("\n[3/7] Bayesian DA")
    include("../stages/stage_3.jl")

    tlog("\n[4/7] Event forecasting")
    include("../stages/stage_4.jl")

    tlog("\n[5/7] Bifurcation diagram")
    include("../stages/stage_5.jl")

    tlog("\n[6/7] Predictability horizon")
    include("../stages/stage_6.jl")

    tlog("\n[7/7] Interval sensitivity")
    include("../stages/stage_7.jl")

    # Signal success to plot worker
    touch(joinpath(DATA_DIR, ".done"))
    tlog("\n=== All compute stages complete ===")
    tlog("Finished: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))")

catch e
    # Signal failure to plot worker
    touch(joinpath(DATA_DIR, ".failed"))
    tlog("\n=== Compute failed ===")
    tlog("Error: $e")
    rethrow(e)
finally
    close(_log_io)
end
