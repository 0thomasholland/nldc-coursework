module SpringSlider

using CairoMakie
using DifferentialEquations
using LinearAlgebra
using Random
using SpecialFunctions
using StaticArrays
using Statistics
using ProgressMeter

include("../params.jl")
include("system.jl")
include("lyapunov.jl")
include("dimension.jl")
include("enkf.jl")
include("da.jl")
include("plots.jl")

export
    # system.jl
    SpringSliderParams, make_params, compute_kappa,
    ode!, jacobian_f,
    sde_diffusion!, sde_diffusion_x23!,
    find_local_maxima, nearest_idx,
    # lyapunov.jl
    lyapunov_spectrum, kaplan_yorke_dim,
    # dimension.jl
    autocorr_zero, theiler_window, correlation_dimension,
    # enkf.jl — forward model operators (legacy; prefer da.jl equivalents)
    init_ensemble, enkf_predict!, enkf_predict_sde!,
    ensemble_mean_var, ensemble_zscore, ensemble_quantile_skill,
    run_enkf,
    # da.jl — shared infrastructure
    make_Aq, ens_mean, ens_anomalies, matsqrt, matsqrt_inv,
    systematic_resample, rand_mean_preserving_rotation, svd_size_reduce,
    # da.jl — forward model
    da_predict!, da_predict_sde!,
    # da.jl — bootstrap PF
    BPFState, bpf_step!, run_bpf,
    # da.jl — IEnKF-Q
    ienkfq_transform_step!, run_ienkfq,
    ienkfq_decoupled_step!, run_ienkfq_decoupled,
    # da.jl — RBPF
    RBPF2Particle, run_rbpf_case1, run_rbpf_case2,
    # da.jl — twin experiment + diagnostics
    generate_truth, generate_truth_ode, run_twin_experiment,
    compute_rmse, normalised_innovations, compute_crps_gaussian,
    # plots.jl — infrastructure
    set_pdf_dir, save_figure,
    PDF_FULL, PDF_COL, PDF_HALF, PDF_THIRD,
    # plots.jl — figures
    plot_timeseries, plot_attractor, plot_correlation_dim,
    plot_sde_ensemble, plot_sde_divergence_3d,
    plot_enkf_assimilation, plot_enkf_smoother_comparison,
    plot_zscore_kde, plot_zscore_sq_kde, plot_zscore_kde_facet, plot_zscore_skill_facet, plot_tracking_skill,
    plot_interval_sensitivity, plot_bifurcation,
    plot_predictability,
    plot_event_forecast_heatmap,
    plot_coverage_zscore

end
