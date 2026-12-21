using DifferentialEquations, StochasticDiffEq, JLD2, Statistics, LinearAlgebra, Random, Printf
const REPO=ENV["SUBMITTED_CODE"]*""
include(joinpath(REPO,"src/SpringSlider.jl")); using .SpringSlider
include(joinpath(REPO,"params.jl"))
D(f)=load(joinpath(REPO,"data",f*".jld2"))
