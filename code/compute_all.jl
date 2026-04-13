"""
Unified compute driver — runs all 7 stages in a single Julia process.

Eliminates repeated startup/compilation overhead from running each stage
as a separate `julia` invocation. Stages run sequentially since they share
global scope; the main win is paying package-loading cost once.

Usage:  julia --project --threads=auto compute_all.jl
"""

using DifferentialEquations, StochasticDiffEq
using Interpolations
using JLD2, Statistics, LinearAlgebra, Random
using ProgressMeter

include("src/SpringSlider.jl");
using .SpringSlider;
include("params.jl")

const DATA_DIR = joinpath(@__DIR__, "data")
mkpath(DATA_DIR)

# Remove stale sentinel files
rm(joinpath(DATA_DIR, ".done"); force=true)
rm(joinpath(DATA_DIR, ".failed"); force=true)

println("=== Unified Compute Pipeline ===\n")

try
    println("[1/7] Deterministic analysis")
    include("stages/stage_1.jl")

    println("\n[2/7] SDE ensemble")
    include("stages/stage_2.jl")

    println("\n[3/7] Bayesian DA")
    include("stages/stage_3.jl")

    println("\n[4/7] Event forecasting")
    include("stages/stage_4.jl")

    println("\n[5/7] Bifurcation diagram")
    include("stages/stage_5.jl")

    println("\n[6/7] Predictability horizon")
    include("stages/stage_6.jl")

    println("\n[7/7] Interval sensitivity")
    include("stages/stage_7.jl")

    # Signal success to plot worker
    touch(joinpath(DATA_DIR, ".done"))
    println("\n=== All compute stages complete ===")

catch e
    # Signal failure to plot worker
    touch(joinpath(DATA_DIR, ".failed"))
    println("\n=== Compute failed ===")
    rethrow(e)
end
