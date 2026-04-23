"""
Section 6: Bifurcation diagram — κ′ sweep with local maxima detection.
Produces: data/bifurcation.jld2
"""
using DifferentialEquations
using JLD2
using ProgressMeter

include("../src/SpringSlider.jl"); using .SpringSlider
include("../params.jl")

const DATA_DIR = joinpath(@__DIR__, "../data"); mkpath(DATA_DIR)
tlog(args...) = println(args...)
include("../stages/stage_5.jl")
