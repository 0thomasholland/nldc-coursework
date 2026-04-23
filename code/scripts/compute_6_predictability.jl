"""
Section 7: Predictability horizon — entropy growth under Liouville push-forward.
Requires: data/deterministic.jld2
Produces: data/predictability.jld2
"""
using DifferentialEquations
using JLD2, Statistics, ProgressMeter

include("../src/SpringSlider.jl"); using .SpringSlider
include("../params.jl")

const DATA_DIR = joinpath(@__DIR__, "../data")
tlog(args...) = println(args...)
include("../stages/stage_6.jl")
