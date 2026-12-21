# Common preamble for standalone compute scripts
using DifferentialEquations, StochasticDiffEq
using JLD2, Statistics, LinearAlgebra, Random, Dates

if !@isdefined(SpringSlider)
    include("src/SpringSlider.jl")
    using .SpringSlider
end

include("params.jl")

if !@isdefined(DATA_DIR)
    const DATA_DIR = joinpath(@__DIR__, "data")
    mkpath(DATA_DIR)
end

if !@isdefined(tlog)
    # Standalone logging (only to terminal)
    tlog(args...) = println(args...)
end
