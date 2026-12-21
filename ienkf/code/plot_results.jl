"""
Generate all figures from pre-computed data files.

Run after compute_all.jl (or individual compute scripts):
  julia --project plot_results.jl

"""

using JLD2, Statistics, LinearAlgebra
using CairoMakie

include("src/SpringSlider.jl");
using .SpringSlider;

include("params.jl")

const DATA_DIR = joinpath(@__DIR__, "data")
const FIGURES_DIR = joinpath(@__DIR__, "..", "figures")
const PDF_DIR = joinpath(@__DIR__, "..", "report", "figures")

mkpath(FIGURES_DIR)
mkpath(PDF_DIR)
set_pdf_dir(PDF_DIR)

function plot_section_1_deterministic()::Bool
    data_file = joinpath(DATA_DIR, "deterministic.jld2")
    if !isfile(data_file)
        println("Skipping Section 1: deterministic.jld2 not found")
        return false
    end
    println("Plotting Section 1 — Deterministic analysis...")
    d = jldopen(data_file, "r")

    t = d["t"]
    x = d["x"]

    plot_timeseries(t, x;
        outpath=joinpath(FIGURES_DIR, "fig1a_timeseries.png"))
    plot_attractor(x;
        outpath=joinpath(FIGURES_DIR, "fig1b_attractor.png"))
    println("  Saved fig1a, fig1b")

    plot_correlation_dim(d["logε_tw"], d["logC_tw"], get(d, "slope_region_tw", nothing), d["d₂_tw"];
        theiler=d["T_theiler"],
        outpath=joinpath(FIGURES_DIR, "fig2a_corrDim_theiler.png"))
    plot_correlation_dim(d["logε_no"], d["logC_no"], get(d, "slope_region_no", nothing), d["d₂_no"];
        theiler=0,
        outpath=joinpath(FIGURES_DIR, "fig2b_corrDim_noTheiler.png"))
    println("  Saved fig2a, fig2b")

    close(d)
    return true
end

function plot_section_2_sde()::Bool
    data_file = joinpath(DATA_DIR, "sde_ensembles.jld2")
    det_file  = joinpath(DATA_DIR, "deterministic.jld2")
    if !isfile(data_file)
        println("Skipping Section 2: sde_ensembles.jld2 not found")
        return false
    end
    println("Plotting Section 2 — SDE analysis...")
    d = jldopen(data_file, "r")

    t_sde       = d["t_sde"]
    σ_VALS      = d["σ_vals"]
    ensemble_x1 = d["ensemble_x1"]

    x_det = jldopen(det_file, "r") do f; f["x"]; end
    t_det = jldopen(det_file, "r") do f; f["t"]; end
    idx_start = findfirst(t_det .>= T_SDE_START)
    N_T_SDE   = length(t_sde)
    x_det_sde_window = x_det[1, idx_start:idx_start+N_T_SDE-1]

    plot_sde_ensemble(t_sde, x_det_sde_window, ensemble_x1, σ_VALS;
        ensemble_color=COLOR_SDE,
        outpath=joinpath(FIGURES_DIR, "fig3_sde_ensemble.png"))
    println("  Saved fig3")

    if haskey(d, "trajs_3d")
        plot_sde_divergence_3d(d["trajs_3d"], d["det_traj_3d"];
            ensemble_color=COLOR_SDE,
            outpath=joinpath(FIGURES_DIR, "fig3c_divergence_3d.png"))
        println("  Saved fig3c")
    end

    if haskey(d, "ensemble_x1_x23")
        plot_sde_ensemble(t_sde, x_det_sde_window, d["ensemble_x1_x23"], σ_VALS;
            ensemble_color=COLOR_SDE_X23,
            outpath=joinpath(FIGURES_DIR, "fig3_sde_ensemble_x23.png"))
        println("  Saved fig3_sde_ensemble_x23")

        if haskey(d, "trajs_3d_x23")
            plot_sde_divergence_3d(d["trajs_3d_x23"], d["det_traj_3d"];
                ensemble_color=COLOR_SDE_X23,
                outpath=joinpath(FIGURES_DIR, "fig3c_divergence_3d_x23.png"))
            println("  Saved fig3c_divergence_3d_x23")
        end
    end

    close(d)
    return true
end

# ---------------------------------------------------------------------------
# Section 3: IEnKF — deterministic truth
# ---------------------------------------------------------------------------

function plot_section_3_enkf_det()::Bool
    data_file = joinpath(DATA_DIR, "enkf_det.jld2")
    if !isfile(data_file)
        println("Skipping Section 3: enkf_det.jld2 not found")
        return false
    end
    println("Plotting Section 3 — IEnKF DA (deterministic truth)...")
    d = jldopen(data_file, "r")

    t_obs              = d["t_obs"]
    t_dense_det        = d["t_dense"]
    x_true_obs         = d["x_true_obs"]
    ens_mean_x1        = d["ens_mean_x1_dense"]
    ens_std_x1         = d["ens_std_x1_dense"]

    # Smoother mean/std from ens_s_hist
    ens_s_hist         = d["ens_s_hist"]
    smooth_mean = [mean(ens_s_hist[n][1, :]) for n in eachindex(ens_s_hist)]
    smooth_std  = [std(ens_s_hist[n][1, :])  for n in eachindex(ens_s_hist)]

    plot_enkf_assimilation(t_obs, ens_mean_x1, ens_std_x1,
        smooth_mean, smooth_std,
        x_true_obs[1, :];
        title="Deterministic truth",
        det_line=(d["det_window_t"], d["det_window_x1"]),
        truth_color=COLOR_ODE,
        truth_label="ODE truth",
        y_obs=d["y_obs"],
        t_dense=t_dense_det,
        outpath=joinpath(FIGURES_DIR, "fig4_enkf_det_assimilation.png"))
    println("  Saved fig4_enkf_det_assimilation")

    plot_enkf_smoother_comparison(t_obs,
        ens_mean_x1, ens_std_x1,
        smooth_mean, smooth_std,
        x_true_obs[1, :];
        t_dense=t_dense_det,
        outpath=joinpath(FIGURES_DIR, "fig4_enkf_det_smoother.png"))
    println("  Saved fig4_enkf_det_smoother")

    close(d)
    return true
end

# ---------------------------------------------------------------------------
# Section 4: IEnKF — SDE truth
# ---------------------------------------------------------------------------

function plot_section_4_enkf_sde()::Bool
    data_file     = joinpath(DATA_DIR, "enkf_sde.jld2")
    det_data_file = joinpath(DATA_DIR, "enkf_det.jld2")
    x23_file      = joinpath(DATA_DIR, "enkf_sde_x23.jld2")
    if !isfile(data_file)
        println("Skipping Section 4: enkf_sde.jld2 not found")
        return false
    end
    println("Plotting Section 4 — IEnKF DA (SDE truth)...")
    d     = jldopen(data_file, "r")
    d_det = isfile(det_data_file) ? jldopen(det_data_file, "r") : nothing
    d_x23 = isfile(x23_file)      ? jldopen(x23_file, "r")      : nothing

    t_obs        = d["t_obs_abs"]
    t_dense_sde  = d["t_dense"]
    x_sde_at_obs = d["x_sde_at_obs"]
    ens_mean_sde = d["ens_mean_x1_dense"]
    ens_std_sde  = d["ens_std_x1_dense"]

    ens_s_hist_sde = d["ens_s_hist"]
    smooth_mean_sde = [mean(ens_s_hist_sde[n][1, :]) for n in eachindex(ens_s_hist_sde)]
    smooth_std_sde  = [std(ens_s_hist_sde[n][1, :])  for n in eachindex(ens_s_hist_sde)]

    sde_line = haskey(d, "t_sde_dense") ? (d["t_sde_dense"], d["x1_sde_dense"]) : nothing

    plot_enkf_assimilation(t_obs, ens_mean_sde, ens_std_sde,
        smooth_mean_sde, smooth_std_sde,
        x_sde_at_obs[1, :];
        title="SDE(x₁) truth, det. model",
        det_line=(d["det_window_t"], d["det_window_x1"]),
        sde_line=sde_line,
        truth_color=COLOR_SDE,
        truth_label="SDE(x₁) truth",
        t_dense=t_dense_sde,
        outpath=joinpath(FIGURES_DIR, "fig5_enkf_sde_assimilation.png"))
    println("  Saved fig5_enkf_sde_assimilation")

    # SDE(x₂x₃) assimilation plot
    if !isnothing(d_x23)
        t_dense_x23  = d_x23["t_dense"]
        ens_mean_x23 = d_x23["ens_mean_x1_dense"]
        ens_std_x23  = d_x23["ens_std_x1_dense"]
        ens_s_hist_x23 = d_x23["ens_s_hist"]
        smooth_mean_x23 = [mean(ens_s_hist_x23[n][1, :]) for n in eachindex(ens_s_hist_x23)]
        smooth_std_x23  = [std(ens_s_hist_x23[n][1, :])  for n in eachindex(ens_s_hist_x23)]
        x23_sde_line = haskey(d_x23, "t_sde_dense") ? (d_x23["t_sde_dense"], d_x23["x1_sde_dense"]) : nothing

        plot_enkf_assimilation(d_x23["t_obs_abs"], ens_mean_x23, ens_std_x23,
            smooth_mean_x23, smooth_std_x23,
            d_x23["x_sde_at_obs"][1, :];
            title="SDE(x₂x₃) truth, det. model",
            det_line=(d_x23["det_window_t"], d_x23["det_window_x1"]),
            sde_line=x23_sde_line,
            truth_color=COLOR_SDE_X23,
            truth_label="SDE(x₂x₃) truth",
            t_dense=t_dense_x23,
            outpath=joinpath(FIGURES_DIR, "fig5_enkf_sde_x23_assimilation.png"))
        println("  Saved fig5_enkf_sde_x23_assimilation")
    end

    # Cross-section comparison plots
    if !isnothing(d_det)
        skill_det       = d_det["skill_det"]
        skill_smooth_det = get(d_det, "skill_smooth_det", nothing)
        skill_sde        = d["skill_sde"]
        skill_smooth_sde = get(d, "skill_smooth_sde", nothing)
        skill_x23        = !isnothing(d_x23) ? d_x23["skill_sde"]        : nothing
        skill_smooth_x23 = !isnothing(d_x23) ? get(d_x23, "skill_smooth_sde", nothing) : nothing

        z_post_x23   = !isnothing(d_x23) ? d_x23["z_scores_sde"]        : nothing
        z_smooth_x23 = !isnothing(d_x23) ? get(d_x23, "z_scores_smooth_sde", nothing) : nothing

        plot_zscore_kde(
            d_det["z_scores_det"], d["z_scores_sde"],
            d_det["z_scores_smooth_det"], d["z_scores_smooth_sde"];
            z_post_sde_x23=z_post_x23, z_smooth_sde_x23=z_smooth_x23,
            outpath=joinpath(FIGURES_DIR, "fig7_zscore_kde.png"))
        println("  Saved fig7_zscore_kde")

        plot_zscore_kde_facet(
            d_det["z_scores_det"], d["z_scores_sde"],
            d_det["z_scores_smooth_det"], d["z_scores_smooth_sde"];
            z_post_sde_x23=z_post_x23, z_smooth_sde_x23=z_smooth_x23,
            outpath=joinpath(FIGURES_DIR, "fig7_zscore_kde_facet.png"))
        println("  Saved fig7_zscore_kde_facet")

        plot_zscore_skill_facet(
            d_det["z_scores_det"], d["z_scores_sde"],
            d_det["z_scores_smooth_det"], d["z_scores_smooth_sde"],
            skill_det, skill_sde, skill_smooth_det, skill_smooth_sde;
            z_post_sde_x23=z_post_x23, z_smooth_sde_x23=z_smooth_x23,
            skill_sde_x23=skill_x23, skill_smooth_sde_x23=skill_smooth_x23,
            outpath=joinpath(FIGURES_DIR, "fig7_zscore_skill_facet.png"))
        println("  Saved fig7_zscore_skill_facet")

        plot_zscore_sq_kde(
            d_det["z_scores_det"], d["z_scores_sde"],
            d_det["z_scores_smooth_det"], d["z_scores_smooth_sde"];
            z_post_sde_x23=z_post_x23, z_smooth_sde_x23=z_smooth_x23,
            outpath=joinpath(FIGURES_DIR, "fig7_zscore_sq_kde.png"))
        println("  Saved fig7_zscore_sq_kde")

        plot_tracking_skill(skill_det, skill_sde;
            skill_sde_x23=skill_x23,
            outpath=joinpath(FIGURES_DIR, "fig6_tracking_skill.png"))
        println("  Saved fig6_tracking_skill")

        close(d_det)
    end

    !isnothing(d_x23) && close(d_x23)
    close(d)
    return true
end

# ---------------------------------------------------------------------------
# Section 5: IEnKF event forecasting (ES-MDA)
# ---------------------------------------------------------------------------

function plot_section_5_enkf_forecast()::Bool
    data_file = joinpath(DATA_DIR, "enkf_event_forecast.jld2")
    if !isfile(data_file)
        println("Skipping Event Forecasting: enkf_event_forecast.jld2 not found")
        return false
    end
    println("Plotting Extension — IEnKF Event Forecasting...")
    d = jldopen(data_file, "r")

    event_times        = d["event_times"]
    future_event_times = d["future_event_times"]
    σ_climate          = d["σ_climate"]
    lyapunov_time      = d["lyapunov_time"]

    ode = (
        t_assim_dense=d["ode_t_assim_dense"],
        t_forecast=d["ode_t_forecast"],
        p_event_assimilation=d["ode_p_event_assim"],
        p_event_forecast=d["ode_p_event_forecast"],
        mean_x1_assim=d["ode_mean_x1_assim"],
        std_x1_assim=d["ode_std_x1_assim"],
        mean_x1_forecast=d["ode_mean_x1_forecast"],
        std_x1_forecast=d["ode_std_x1_forecast"],
        x1_true_assim=d["ode_x1_true_assim"],
        x1_true_forecast=d["ode_x1_true_forecast"],
        T_skill_horizon=d["ode_T_skill_horizon"],
        T_coverage=get(d, "ode_T_coverage", 0.0),
        t_true_hires=Float64[], x1_true_hires=Float64[],
        t_obs_all=d["t_obs_all"],
    )
    sde = (
        t_assim_dense=d["sde_t_assim_dense"],
        t_forecast=d["sde_t_forecast"],
        p_event_assimilation=d["sde_p_event_assim"],
        p_event_forecast=d["sde_p_event_forecast"],
        mean_x1_assim=d["sde_mean_x1_assim"],
        std_x1_assim=d["sde_std_x1_assim"],
        mean_x1_forecast=d["sde_mean_x1_forecast"],
        std_x1_forecast=d["sde_std_x1_forecast"],
        x1_true_assim=d["sde_x1_true_assim"],
        x1_true_forecast=d["sde_x1_true_forecast"],
        T_skill_horizon=d["sde_T_skill_horizon"],
        T_coverage=get(d, "sde_T_coverage", 0.0),
        t_true_hires=Float64[], x1_true_hires=Float64[],
        t_obs_all=d["t_obs_all"],
    )
    sde_x23 = haskey(d, "sde_x23_t_forecast") ? (
        t_assim_dense=d["sde_x23_t_assim_dense"],
        t_forecast=d["sde_x23_t_forecast"],
        p_event_assimilation=d["sde_x23_p_event_assim"],
        p_event_forecast=d["sde_x23_p_event_forecast"],
        mean_x1_assim=d["sde_x23_mean_x1_assim"],
        std_x1_assim=d["sde_x23_std_x1_assim"],
        mean_x1_forecast=d["sde_x23_mean_x1_forecast"],
        std_x1_forecast=d["sde_x23_std_x1_forecast"],
        x1_true_assim=d["sde_x23_x1_true_assim"],
        x1_true_forecast=d["sde_x23_x1_true_forecast"],
        T_skill_horizon=d["sde_x23_T_skill_horizon"],
        T_coverage=get(d, "sde_x23_T_coverage", 0.0),
        t_true_hires=Float64[], x1_true_hires=Float64[],
        t_obs_all=d["t_obs_all"],
    ) : nothing

    max_lt = 200.0

    plot_event_forecast_heatmap(
        ode.t_assim_dense, ode.t_forecast,
        event_times, future_event_times,
        ode.p_event_assimilation, ode.p_event_forecast,
        ode.mean_x1_assim, ode.std_x1_assim,
        ode.mean_x1_forecast, ode.std_x1_forecast,
        ode.x1_true_assim, ode.x1_true_forecast,
        σ_climate, ode.T_skill_horizon;
        t_assim=ode.t_assim_dense,
        title="ODE truth (IEnKF)",
        outpath=joinpath(FIGURES_DIR, "figE_enkf_forecast_ode.png"),
        max_lead_time=max_lt)
    println("  Saved figE_enkf_forecast_ode")

    plot_event_forecast_heatmap(
        sde.t_assim_dense, sde.t_forecast,
        event_times, future_event_times,
        sde.p_event_assimilation, sde.p_event_forecast,
        sde.mean_x1_assim, sde.std_x1_assim,
        sde.mean_x1_forecast, sde.std_x1_forecast,
        sde.x1_true_assim, sde.x1_true_forecast,
        σ_climate, sde.T_skill_horizon;
        t_assim=sde.t_assim_dense,
        title="SDE(x₁) truth (IEnKF)",
        outpath=joinpath(FIGURES_DIR, "figE_enkf_forecast_sde.png"),
        max_lead_time=max_lt)
    println("  Saved figE_enkf_forecast_sde")

    if !isnothing(sde_x23)
        plot_event_forecast_heatmap(
            sde_x23.t_assim_dense, sde_x23.t_forecast,
            event_times, future_event_times,
            sde_x23.p_event_assimilation, sde_x23.p_event_forecast,
            sde_x23.mean_x1_assim, sde_x23.std_x1_assim,
            sde_x23.mean_x1_forecast, sde_x23.std_x1_forecast,
            sde_x23.x1_true_assim, sde_x23.x1_true_forecast,
            σ_climate, sde_x23.T_skill_horizon;
            t_assim=sde_x23.t_assim_dense,
            title="SDE(x₂x₃) truth (IEnKF)",
            outpath=joinpath(FIGURES_DIR, "figE_enkf_forecast_sde_x23.png"),
            max_lead_time=max_lt)
        println("  Saved figE_enkf_forecast_sde_x23")
    end

    all_horizons = [ode.T_skill_horizon, sde.T_skill_horizon]
    !isnothing(sde_x23) && push!(all_horizons, sde_x23.T_skill_horizon)


    cov_datasets = [ode, sde]
    cov_labels   = ["ODE truth", "SDE(x₁) truth"]
    cov_colors   = [COLOR_ODE, COLOR_SDE]
    if !isnothing(sde_x23)
        push!(cov_datasets, sde_x23)
        push!(cov_labels,   "SDE(x₂x₃) truth")
        push!(cov_colors,   COLOR_SDE_X23)
    end
    plot_coverage_zscore(cov_datasets, cov_labels, cov_colors, lyapunov_time;
        outpath=joinpath(FIGURES_DIR, "figE_enkf_coverage_zscore.png"))
    println("  Saved figE_enkf_coverage_zscore")

    close(d)
    return true
end

# ---------------------------------------------------------------------------
# Section 6: Bifurcation (unchanged)
# ---------------------------------------------------------------------------

function plot_section_6_bifurcation()::Bool
    data_file = joinpath(DATA_DIR, "bifurcation.jld2")
    if !isfile(data_file)
        println("Skipping Bifurcation: bifurcation.jld2 not found")
        return false
    end
    println("Plotting Extension — Bifurcation...")
    d = jldopen(data_file, "r")
    plot_bifurcation(d["kappa_prime_vals"], d["maxima_by_kappa"];
        κ_default=0.8544,
        outpath=joinpath(FIGURES_DIR, "figE1_bifurcation.png"))
    println("  Saved figE1")
    close(d)
    return true
end

# ---------------------------------------------------------------------------
# Section 7: IEnKF interval sensitivity
# ---------------------------------------------------------------------------

function plot_section_7_enkf_sensitivity()::Bool
    data_file = joinpath(DATA_DIR, "enkf_interval_sensitivity.jld2")
    if !isfile(data_file)
        println("Skipping Interval Sensitivity: enkf_interval_sensitivity.jld2 not found")
        return false
    end
    println("Plotting Extension — IEnKF Interval Sensitivity...")
    d = jldopen(data_file, "r")
    plot_interval_sensitivity(d["dt_obs_values"], d["tau_L"],
        d["enkf_rmse"], d["enkf_spread"], d["enkf_zstd"];
        outpath=joinpath(FIGURES_DIR, "figE_enkf_interval_sensitivity.png"))
    println("  Saved figE_enkf_interval_sensitivity")
    close(d)
    return true
end


println("=== Generating Figures ===")

plot_section_1_deterministic()
plot_section_2_sde()

plot_section_3_enkf_det()
plot_section_4_enkf_sde()
plot_section_5_enkf_forecast()
plot_section_6_bifurcation()
plot_section_7_enkf_sensitivity()

println("\n=== All figures done! ===")
