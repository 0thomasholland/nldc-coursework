module SpringSlider

using CairoMakie
using DifferentialEquations
using Interpolations
using LinearAlgebra
using Random
using StaticArrays
using Statistics
using ProgressMeter

include("../params.jl")
include("system.jl")
include("lyapunov.jl")
include("dimension.jl")
include("bayesian.jl")
include("plots.jl")

export
    # system.jl
    SpringSliderParams, make_params, compute_kappa,
    ode!, ode_static, jacobian_f, trace_jac,
    aug_backward_static, aug_forward_static,
    sde_diffusion!, sde_diffusion_x23!,
    find_local_maxima, nearest_idx,
    # lyapunov.jl
    lyapunov_spectrum, kaplan_yorke_dim,
    # dimension.jl
    theiler_window, theiler_window_efold,
    autocorr_zero, autocorr_efold,
    correlation_dimension, theiler_sweep, correlation_dimension_multi,
    correlation_counts, dimension_fit, dimension_jackknife,
    # bayesian.jl
    make_grid, gaussian_prior, grid_volume, normalise_pdf!,
    FlowMap, build_flow_map, transport!,
    predict_step!, analysis_step!, reanalysis,
    smooth_step_rts!, smoother_history,
    marginal_x1, marginal_x2, marginal_x3,
    event_probability, posterior_mean_var, true_state_quantile,
    run_assimilation,
    # plots.jl — infrastructure
    set_pdf_dir, save_figure,
    PDF_FULL, PDF_COL, PDF_HALF, PDF_THIRD,
    # plots.jl — figures
    plot_timeseries, plot_attractor, plot_lyapunov, plot_correlation_dim,
    plot_autocorr, plot_theiler_sweep, plot_local_slope,
    plot_sde_ensemble, plot_sde_divergence_3d, plot_sde_spread, plot_recurrence_hist,
    plot_assimilation, plot_assimilation_lines,
    plot_assimilation_x123, plot_assimilation_lines_x123,
    plot_da_snapshots, plot_reanalysis,
    plot_zscore_kde, plot_zscore_sq_kde, plot_zscore_kde_facet, plot_zscore_skill_facet, plot_zscore_timeseries, plot_tracking_skill,
    _compute_pit, _compute_rank_hist, plot_pit_rank_facet,
    plot_smoother_comparison_all,
    plot_phase_plane_push, plot_interval_sensitivity, plot_bifurcation,
    kl_divergence, plot_kl_divergence, plot_predictability,
    plot_event_forecast_heatmap, plot_event_forecast_comparison, plot_event_forecast_rmse_comparison,
    plot_event_forecast_pdf_comparison, plot_event_forecast_pdf_zscore_comparison,
    plot_forecast_skill_horizon, plot_coverage_zscore, plot_coverage_fraction,
    attractor_entropy, differential_entropy

end
