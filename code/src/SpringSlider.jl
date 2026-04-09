module SpringSlider

using CairoMakie
using DifferentialEquations
using Interpolations
using LinearAlgebra
using Random
using StaticArrays
using Statistics

include("system.jl")
include("lyapunov.jl")
include("dimension.jl")
include("bayesian.jl")
include("enkf.jl")
include("plots.jl")

export
    # system.jl
    SpringSliderParams, make_params, compute_kappa,
    ode!, ode_neg!, jacobian_f, trace_jac,
    sde_diffusion!,
    # lyapunov.jl
    lyapunov_spectrum, kaplan_yorke_dim,
    # dimension.jl
    autocorr_zero, theiler_window, correlation_dimension,
    # bayesian.jl
    make_grid, gaussian_prior, predict_step!, analysis_step!, reanalysis,
    marginal_x1, event_probability, posterior_mean_var, true_state_quantile,
    # enkf.jl
    init_ensemble, enkf_predict!, enkf_analysis!,
    ensemble_mean_var, enkf_rank_fraction,
    # plots.jl
    plot_timeseries, plot_attractor, plot_lyapunov,
    plot_sde_ensemble, plot_assimilation, plot_interval_sensitivity,
    plot_event_forecast_heatmap, plot_event_forecast_comparison, plot_forecast_skill_horizon

end
