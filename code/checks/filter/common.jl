const R=ENV["SUBMITTED_CODE"]*""
const OUT=(get(ENV,"CHECKS_OUT",tempdir()))
using DifferentialEquations, StochasticDiffEq, Interpolations, JLD2, Statistics, LinearAlgebra, Random, StaticArrays, Printf
include(joinpath(R,"src/SpringSlider.jl")); using .SpringSlider; include(joinpath(R,"params.jl"))
