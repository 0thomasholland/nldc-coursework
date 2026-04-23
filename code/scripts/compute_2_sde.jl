"""
Section 2: SDE ensemble analysis — divergence, recurrence, phase-plane push.
Requires: data/deterministic.jld2
Produces: data/sde_ensembles.jld2
"""
using DifferentialEquations, StochasticDiffEq
using JLD2, Statistics, ProgressMeter, Random

include("../src/SpringSlider.jl"); using .SpringSlider
include("../params.jl")

const DATA_DIR = joinpath(@__DIR__, "../data")
tlog(args...) = println(args...)
include("../stages/stage_2.jl")
