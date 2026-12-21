"""
Two-state-variable rate-and-state spring-slider with radiation damping and additive noise,
and three filters that estimate its state from noisy observations of x₁.
"""
module SpringSlider

using LinearAlgebra, Random, Statistics, StaticArrays
using OrdinaryDiffEqVerner: ODEProblem, ReturnCode, Vern9, remake, solve

include("model.jl")
include("simulate.jl")
include("chaos.jl")
include("particles.jl")
include("ienkf.jl")
include("grid.jl")
include("scores.jl")

export Slider, with_noise, drift, jacobian, V3
export simulate, propagate, propagate!, flow, observe, attractor, slip_events, next_event
export lyapunov, kaplan_yorke
export correlation_counts, dimension_fit, dimension_jackknife
export Prior, Estimate, assimilate, ParticleFilter, IEnKF, GridFilter
export noise_covariance, flow_map, deposit!, moments, density
export crps, rank_of, score, bootstrap, forecast

end
