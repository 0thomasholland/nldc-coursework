"""
Section 1: Deterministic ODE analysis — Lyapunov spectrum, correlation dimension.
Produces: data/deterministic.jld2
"""
using DifferentialEquations
using JLD2, Statistics, LinearAlgebra

include("../src/SpringSlider.jl"); using .SpringSlider
include("../params.jl")

const DATA_DIR = joinpath(@__DIR__, "../data"); mkpath(DATA_DIR)
tlog(args...) = println(args...)
include("../stages/stage_1.jl")
