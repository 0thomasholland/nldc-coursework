const R=ENV["SUBMITTED_CODE"]*""
include(R*"/src/SpringSlider.jl"); using .SpringSlider
using JLD2, Statistics, LinearAlgebra, Printf, StaticArrays, DifferentialEquations, Random
const D=R*"/data/"
const S=get(ENV,"CHECKS_OUT",tempdir())*"/"
