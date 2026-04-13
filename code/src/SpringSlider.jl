module SpringSlider

using CairoMakie
using DifferentialEquations
using LinearAlgebra
using Random
using StaticArrays
using Statistics
using ProgressMeter

include("../params.jl")
include("system.jl")
include("lyapunov.jl")
include("dimension.jl")
include("enkf.jl")
include("plots.jl")

export
    # system.jl
    SpringSliderParams, make_params, compute_kappa,
    ode!, ode_neg!, ode_static, jacobian_f, trace_jac,
    aug_backward_static, aug_forward_static,
    sde_diffusion!, sde_diffusion_x23!,
    find_local_maxima, nearest_idx,
    # lyapunov.jl
    lyapunov_spectrum, kaplan_yorke_dim,
    # dimension.jl
    autocorr_zero, theiler_window, correlation_dimension,
    # enkf.jl
    init_ensemble, enkf_predict!, enkf_predict_sde!, enkf_analysis!, ienkf_analysis!, ienkf_q_analysis!,
    ensemble_mean_var, ensemble_zscore, ensemble_quantile_skill,
    ensemble_rmse, ensemble_spread,
    ensemble_smoother, run_enkf,
    # plots.jl — infrastructure
    set_pdf_dir, save_figure,
    PDF_FULL, PDF_COL, PDF_HALF, PDF_THIRD,
    # plots.jl — figures
    plot_timeseries, plot_attractor, plot_lyapunov, plot_correlation_dim,
    plot_sde_ensemble, plot_sde_divergence_3d, plot_sde_spread, plot_recurrence_hist,
    plot_enkf_assimilation, plot_enkf_snapshots, plot_enkf_smoother_comparison,
    plot_zscore_kde, plot_zscore_sq_kde, plot_zscore_kde_facet, plot_zscore_skill_facet, plot_zscore_timeseries, plot_tracking_skill,
    plot_phase_plane_push, plot_interval_sensitivity, plot_bifurcation,
    plot_predictability,
    plot_event_forecast_heatmap, plot_event_forecast_comparison, plot_event_forecast_rmse_comparison,
    plot_forecast_skill_horizon, plot_coverage_zscore, plot_coverage_zscore_abs,
    attractor_entropy, differential_entropy

end
