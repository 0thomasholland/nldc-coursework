"""
Sections 3+4: Bayesian data assimilation — deterministic truth + SDE truth.
Requires: data/deterministic.jld2
Produces: data/bayes_det.jld2, data/bayes_sde.jld2, data/bayes_sde_x23.jld2
"""
using DifferentialEquations, StochasticDiffEq
using JLD2, Statistics, Random

include("../src/SpringSlider.jl"); using .SpringSlider
include("../params.jl")

const DATA_DIR = joinpath(@__DIR__, "../data")
tlog(args...) = println(args...)
include("../stages/stage_3.jl")
