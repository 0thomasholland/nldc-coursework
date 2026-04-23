"""
Section 5: Event-based Bayesian forecasting — assimilation around slip events,
free forecast, skill horizon.
Requires: data/deterministic.jld2
Produces: data/event_forecast.jld2
"""
using DifferentialEquations, StochasticDiffEq
using Interpolations
using JLD2, Statistics, LinearAlgebra, Random
using ProgressMeter

include("../src/SpringSlider.jl"); using .SpringSlider
include("../params.jl")

const DATA_DIR = joinpath(@__DIR__, "../data")
tlog(args...) = println(args...)
include("../stages/stage_4.jl")
