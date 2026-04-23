"""
Section 8: Observation interval sensitivity — grid filter across 7 intervals.
Requires: data/deterministic.jld2
Produces: data/interval_sensitivity.jld2
"""
using DifferentialEquations
using JLD2, Statistics, Random, ProgressMeter

include("../src/SpringSlider.jl"); using .SpringSlider
include("../params.jl")

const DATA_DIR = joinpath(@__DIR__, "../data")
tlog(args...) = println(args...)
include("../stages/stage_7.jl")
