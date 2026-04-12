"""
Generate all figures from pre-computed data files.

Run after compute_all.jl (or individual compute scripts):
  julia --project plot_results.jl
"""

using JLD2, Statistics, LinearAlgebra
using CairoMakie

include("src/SpringSlider.jl");
using .SpringSlider;

const DATA_DIR = joinpath(@__DIR__, "data")
const FIGURES_DIR = joinpath(@__DIR__, "..", "figures")
const PDF_DIR = joinpath(@__DIR__, "..", "report", "figures")

mkpath(FIGURES_DIR)
mkpath(PDF_DIR)
set_pdf_dir(PDF_DIR)

println("=== Generating Figures ===")

# ═══════════════════════════════════════════════════════════════════════════════
# Section 1: Deterministic analysis
# ═══════════════════════════════════════════════════════════════════════════════
let data_file = joinpath(DATA_DIR, "deterministic.jld2")
    if !isfile(data_file)
        println("Skipping Section 1: deterministic.jld2 not found")
        return
    end
    println("Plotting Section 1 — Deterministic analysis...")
    d = jldopen(data_file, "r")

    t = d["t"]
    x = d["x"]
    # plot_timeseries(t, x; outpath=joinpath(FIGURES_DIR, "fig1a_timeseries.png"))
    # plot_attractor(x; outpath=joinpath(FIGURES_DIR, "fig1b_attractor.png"))
    # println("  Saved fig1a, fig1b")

    # plot_lyapunov(d["λ_history"]; outpath=joinpath(FIGURES_DIR, "fig1c_lyapunov.png"))
    # println("  Saved fig1c")

    plot_correlation_dim(d["logε_tw"], d["logC_tw"], get(d, "slope_region_tw", nothing), d["d₂_tw"];
        theiler=d["T_theiler"],
        outpath=joinpath(FIGURES_DIR, "fig2a_corrDim_theiler.png"))
    plot_correlation_dim(d["logε_no"], d["logC_no"], get(d, "slope_region_no", nothing), d["d₂_no"];
        theiler=0,
        outpath=joinpath(FIGURES_DIR, "fig2b_corrDim_noTheiler.png"))
    println("  Saved fig2a, fig2b")

    close(d)
end

# ═══════════════════════════════════════════════════════════════════════════════
# Section 2: SDE ensemble analysis
# ═══════════════════════════════════════════════════════════════════════════════
let data_file = joinpath(DATA_DIR, "sde_ensembles.jld2")
    det_file = joinpath(DATA_DIR, "deterministic.jld2")
    if !isfile(data_file)
        println("Skipping Section 2: sde_ensembles.jld2 not found")
        return
    end
    println("Plotting Section 2 — SDE analysis...")
    d = jldopen(data_file, "r")

    t_sde = d["t_sde"]
    σ_VALS = d["σ_vals"]
    ensemble_x1 = d["ensemble_x1"]
    intervals_det = d["intervals_det"]
    intervals_sde = d["intervals_sde"]
    u0_sde = d["u0_sde"]

    # Deterministic reference for SDE window
    x_det = jldopen(det_file, "r") do f
        f["x"]
    end
    T_SDE_START = 400.0
    t_det = jldopen(det_file, "r") do f
        f["t"]
    end
    idx_start = findfirst(t_det .>= T_SDE_START)
    N_T_SDE = length(t_sde)
    x_det_sde_window = x_det[1, idx_start:idx_start+N_T_SDE-1]

    plot_sde_ensemble(t_sde, x_det_sde_window, ensemble_x1, σ_VALS;
        outpath=joinpath(FIGURES_DIR, "fig3_sde_ensemble.png"))
    println("  Saved fig3")

    # plot_recurrence_hist(intervals_det, intervals_sde, σ_VALS;
    #     outpath=joinpath(FIGURES_DIR, "fig3b_recurrence.png"))
    # println("  Saved fig3b")

    if haskey(d, "trajs_3d")
        plot_sde_divergence_3d(d["trajs_3d"], d["det_traj_3d"];
            outpath=joinpath(FIGURES_DIR, "fig3c_divergence_3d.png"))
        println("  Saved fig3c")
    end

    # idx_spread = findall(t -> 401 <= t <= 540, t_sde)
    # plot_sde_spread(t_sde[idx_spread], [mat[idx_spread, :] for mat in ensemble_x1], σ_VALS;
    #     outpath=joinpath(FIGURES_DIR, "fig3d_sde_spread.png"))
    # println("  Saved fig3d")

    # if haskey(d, "snapshot_clouds")
    #     plot_phase_plane_push(d["snapshot_clouds"], d["PUSH_SNAPSHOT_OFFSETS"], x_det, u0_sde;
    #         outpath=joinpath(FIGURES_DIR, "fig3e_phase_push.png"))
    #     println("  Saved fig3e")
    # end

    # SDE(x₂x₃) ensemble plots
    if haskey(d, "ensemble_x1_x23")
        ensemble_x1_x23 = d["ensemble_x1_x23"]
        intervals_sde_x23 = d["intervals_sde_x23"]

        plot_sde_ensemble(t_sde, x_det_sde_window, ensemble_x1_x23, σ_VALS;
            outpath=joinpath(FIGURES_DIR, "fig3_sde_ensemble_x23.png"))
        println("  Saved fig3_sde_ensemble_x23")

        # plot_recurrence_hist(intervals_det, intervals_sde_x23, σ_VALS;
        #     outpath=joinpath(FIGURES_DIR, "fig3b_recurrence_x23.png"))
        # println("  Saved fig3b_recurrence_x23")

        if haskey(d, "trajs_3d_x23")
            plot_sde_divergence_3d(d["trajs_3d_x23"], d["det_traj_3d"];
                outpath=joinpath(FIGURES_DIR, "fig3c_divergence_3d_x23.png"))
            println("  Saved fig3c_divergence_3d_x23")
        end

        # plot_sde_spread(t_sde[idx_spread], [mat[idx_spread, :] for mat in ensemble_x1_x23], σ_VALS;
        #     outpath=joinpath(FIGURES_DIR, "fig3d_sde_spread_x23.png"))
        # println("  Saved fig3d_sde_spread_x23")

        # if haskey(d, "snapshot_clouds_x23")
        #     plot_phase_plane_push(d["snapshot_clouds_x23"], d["PUSH_SNAPSHOT_OFFSETS"], x_det, u0_sde;
        #         outpath=joinpath(FIGURES_DIR, "fig3e_phase_push_x23.png"))
        #     println("  Saved fig3e_phase_push_x23")
        # end
    end

    close(d)
end

# ═══════════════════════════════════════════════════════════════════════════════
# Section 3: Bayesian DA — deterministic truth
# ═══════════════════════════════════════════════════════════════════════════════
let data_file = joinpath(DATA_DIR, "bayes_det.jld2")
    if !isfile(data_file)
        println("Skipping Section 3: bayes_det.jld2 not found")
        return
    end
    println("Plotting Section 3 — Bayesian DA (deterministic truth)...")
    d = jldopen(data_file, "r")

    t_obs = d["t_obs"]
    x1_nodes = d["x1_nodes"]
    x_true_obs = d["x_true_obs"]
    marg_prior0 = d["marg_prior0"]
    marg_reana = d["marg_reana"]
    μ₀ = d["μ₀"]
    kl_hist = d["kl_hist"]
    y_obs = d["y_obs"]
    prior_marg_hist = d["prior_marg_hist"]
    post_marg_hist = d["post_marg_hist"]

    # Assimilation heatmap + smoother
    if haskey(d, "post_marg_dense") && haskey(d, "smoother_marginals")
        plot_assimilation(t_obs, d["post_marg_dense"], d["smoother_marginals"], x1_nodes,
            x_true_obs[1, :];
            title="Deterministic truth",
            t_prior=d["t_prior_dense"],
            t_post=d["t_post_dense"],
            det_line=(d["det_window_t"], d["det_window_x1"]),
            outpath=joinpath(FIGURES_DIR, "fig4_bayes_det_assimilation.png"))
        println("  Saved fig4")
    end

    # plot_reanalysis(x1_nodes, marg_prior0, marg_reana;
    #     x_true_0=μ₀[1],
    #     outpath=joinpath(FIGURES_DIR, "fig4b_bayes_det_reanalysis.png"))
    # println("  Saved fig4b")

    # # DA snapshots
    # SNAP_OBS = [1, 4, 7, 10]
    # snap_t = [t_obs[n] for n in SNAP_OBS]
    # snap_true = [x_true_obs[1, n] for n in SNAP_OBS]
    # snap_yobs = [y_obs[n] for n in SNAP_OBS]
    # snap_prior = [prior_marg_hist[n] for n in SNAP_OBS]
    # snap_post = [post_marg_hist[n] for n in SNAP_OBS]

    # plot_da_snapshots(x1_nodes, marg_prior0,
    #     snap_prior, snap_post,
    #     snap_true, snap_yobs, snap_t, SNAP_OBS;
    #     σ_obs=0.05,
    #     outpath=joinpath(FIGURES_DIR, "fig4c_da_snapshots.png"))
    # println("  Saved fig4c")

    # plot_kl_divergence(t_obs, kl_hist, x_true_obs[1, :];
    #     title="Deterministic truth",
    #     outpath=joinpath(FIGURES_DIR, "figE2a_kl_det.png"))
    # println("  Saved figE2a")

    close(d)
end

# ═══════════════════════════════════════════════════════════════════════════════
# Section 4: Bayesian DA — SDE truth (x₁ noise)
# ═══════════════════════════════════════════════════════════════════════════════
let data_file = joinpath(DATA_DIR, "bayes_sde.jld2")
    det_bayes_file = joinpath(DATA_DIR, "bayes_det.jld2")
    x23_file = joinpath(DATA_DIR, "bayes_sde_x23.jld2")
    if !isfile(data_file)
        println("Skipping Section 4: bayes_sde.jld2 not found")
        return
    end
    println("Plotting Section 4 — Bayesian DA (SDE truth)...")
    d = jldopen(data_file, "r")

    t_obs_abs = d["t_obs_abs"]
    x1_nodes = d["x1_nodes"]
    x_sde_at_obs = d["x_sde_at_obs"]
    x_sde_initial = d["x_sde_initial"]
    marg_prior0 = d["marg_prior0"]
    marg_reana = d["marg_reana"]
    kl_hist = d["kl_hist"]
    prior_marg_hist = d["prior_marg_hist"]
    post_marg_hist = d["post_marg_hist"]
    y_obs_sde = d["y_obs_sde"]
    skill_sde = d["skill_sde"]

    # Assimilation heatmap + smoother
    if haskey(d, "post_marg_dense") && haskey(d, "smoother_marginals")
        sde_line = haskey(d, "t_sde_dense") ? (d["t_sde_dense"], d["x1_sde_dense"]) : nothing
        plot_assimilation(t_obs_abs, d["post_marg_dense"], d["smoother_marginals"], x1_nodes,
            x_sde_at_obs[1, :];
            title="SDE(x₁) truth, det. model",
            t_prior=d["t_prior_dense"],
            t_post=d["t_post_dense"],
            det_line=(d["det_window_t"], d["det_window_x1"]),
            sde_line=sde_line,
            outpath=joinpath(FIGURES_DIR, "fig5_bayes_sde_assimilation.png"))
        println("  Saved fig5")
    end

    # plot_reanalysis(x1_nodes, marg_prior0, marg_reana;
    #     x_true_0=x_sde_initial[1],
    #     outpath=joinpath(FIGURES_DIR, "fig5b_bayes_sde_reanalysis.png"))
    # println("  Saved fig5b")

    # DA snapshots
    SNAP_OBS = [1, 4, 7, 10]
    # snap_t = [t_obs_abs[n] for n in SNAP_OBS]
    # snap_true = [x_sde_at_obs[1, n] for n in SNAP_OBS]
    # snap_yobs = [y_obs_sde[n] for n in SNAP_OBS]
    # snap_prior = [prior_marg_hist[n] for n in SNAP_OBS]
    # snap_post = [post_marg_hist[n] for n in SNAP_OBS]

    # plot_da_snapshots(x1_nodes, marg_prior0,
    #     snap_prior, snap_post,
    #     snap_true, snap_yobs, snap_t, SNAP_OBS;
    #     σ_obs=0.05,
    #     outpath=joinpath(FIGURES_DIR, "fig5c_da_snapshots_sde.png"))
    # println("  Saved fig5c")

    # plot_kl_divergence(t_obs_abs, kl_hist, x_sde_at_obs[1, :];
    #     title="SDE(x₁) truth, det. model",
    #     outpath=joinpath(FIGURES_DIR, "figE2b_kl_sde.png"))
    # println("  Saved figE2b")

    # ── SDE(x₂x₃) truth per-case plots ──
    d_x23 = isfile(x23_file) ? jldopen(x23_file, "r") : nothing
    if !isnothing(d_x23)
        println("  Plotting Section 4b — Bayesian DA (SDE x₂x₃ truth)...")
        x23_x1_nodes = d_x23["x1_nodes"]
        x23_at_obs = d_x23["x_sde_at_obs"]
        x23_initial = d_x23["x_sde_initial"]

        if haskey(d_x23, "post_marg_dense") && haskey(d_x23, "smoother_marginals")
            x23_sde_line = haskey(d_x23, "t_sde_dense") ? (d_x23["t_sde_dense"], d_x23["x1_sde_dense"]) : nothing
            plot_assimilation(d_x23["t_obs_abs"], d_x23["post_marg_dense"], d_x23["smoother_marginals"],
                x23_x1_nodes, x23_at_obs[1, :];
                title="SDE(x₂x₃) truth, det. model",
                t_prior=d_x23["t_prior_dense"],
                t_post=d_x23["t_post_dense"],
                det_line=(d_x23["det_window_t"], d_x23["det_window_x1"]),
                sde_line=x23_sde_line,
                outpath=joinpath(FIGURES_DIR, "fig5_bayes_sde_x23_assimilation.png"))
            println("  Saved fig5_bayes_sde_x23_assimilation")
        end

        # plot_reanalysis(x23_x1_nodes, d_x23["marg_prior0"], d_x23["marg_reana"];
        #     x_true_0=x23_initial[1],
        #     outpath=joinpath(FIGURES_DIR, "fig5b_bayes_sde_x23_reanalysis.png"))
        # println("  Saved fig5b_bayes_sde_x23_reanalysis")

        # snap_t_x23 = [d_x23["t_obs_abs"][n] for n in SNAP_OBS]
        # snap_true_x23 = [x23_at_obs[1, n] for n in SNAP_OBS]
        # snap_yobs_x23 = [d_x23["y_obs_sde"][n] for n in SNAP_OBS]
        # snap_prior_x23 = [d_x23["prior_marg_hist"][n] for n in SNAP_OBS]
        # snap_post_x23 = [d_x23["post_marg_hist"][n] for n in SNAP_OBS]

        # plot_da_snapshots(x23_x1_nodes, d_x23["marg_prior0"],
        #     snap_prior_x23, snap_post_x23,
        #     snap_true_x23, snap_yobs_x23, snap_t_x23, SNAP_OBS;
        #     σ_obs=0.05,
        #     outpath=joinpath(FIGURES_DIR, "fig5c_da_snapshots_sde_x23.png"))
        # println("  Saved fig5c_da_snapshots_sde_x23")

        # plot_kl_divergence(d_x23["t_obs_abs"], d_x23["kl_hist"], x23_at_obs[1, :];
        #     title="SDE(x₂x₃) truth, det. model",
        #     outpath=joinpath(FIGURES_DIR, "figE2b_kl_sde_x23.png"))
        # println("  Saved figE2b_kl_sde_x23")
    end

    # Cross-section comparison plots (need Section 3 data too)
    if isfile(det_bayes_file)
        d_det = jldopen(det_bayes_file, "r")
        skill_det = d_det["skill_det"]

        # Optional x23 data for comparison plots
        skill_x23 = !isnothing(d_x23) ? d_x23["skill_sde"] : nothing

        # plot_tracking_skill(t_obs_abs, skill_det, skill_sde;
        #     skill_sde_x23=skill_x23,
        #     outpath=joinpath(FIGURES_DIR, "fig6_tracking_skill_comparison.png"))
        # println("  Saved fig6")

        if haskey(d, "z_scores_sde") && haskey(d_det, "z_scores_det")
            z_post_x23 = !isnothing(d_x23) && haskey(d_x23, "z_scores_sde") ? d_x23["z_scores_sde"] : nothing
            z_smooth_x23 = !isnothing(d_x23) && haskey(d_x23, "z_scores_smooth_sde") ? d_x23["z_scores_smooth_sde"] : nothing
            z_prior_x23 = !isnothing(d_x23) && haskey(d_x23, "z_scores_prior_sde") ? d_x23["z_scores_prior_sde"] : nothing

            plot_zscore_kde(
                d_det["z_scores_det"], d["z_scores_sde"],
                d_det["z_scores_smooth_det"], d["z_scores_smooth_sde"];
                z_post_sde_x23=z_post_x23, z_smooth_sde_x23=z_smooth_x23,
                outpath=joinpath(FIGURES_DIR, "fig7_zscore_kde.png"))
            println("  Saved fig7")

            # plot_zscore_timeseries(t_obs_abs,
            #     d_det["z_scores_det"], d["z_scores_sde"],
            #     d_det["z_scores_prior_det"], d["z_scores_prior_sde"];
            #     z_post_sde_x23=z_post_x23, z_pred_sde_x23=z_prior_x23,
            #     outpath=joinpath(FIGURES_DIR, "fig7b_zscore_timeseries.png"))
            # println("  Saved fig7b")
        end

        close(d_det)
    end

    !isnothing(d_x23) && close(d_x23)
    close(d)
end

# ═══════════════════════════════════════════════════════════════════════════════
# Extension: Event forecasting
# ═══════════════════════════════════════════════════════════════════════════════
let data_file = joinpath(DATA_DIR, "event_forecast.jld2")
    if !isfile(data_file)
        println("Skipping Event Forecasting: event_forecast.jld2 not found")
        return
    end
    println("Plotting Extension — Event forecasting...")
    d = jldopen(data_file, "r")

    event_times = d["event_times"]
    future_event_times = d["future_event_times"]
    σ_climate = d["σ_climate"]
    lyapunov_time = d["lyapunov_time"]

    # Reconstruct named tuples for the plot functions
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
        title="ODE truth (matched)",
        outpath=joinpath(FIGURES_DIR, "figE_forecast_ode.png"),
        max_lead_time=max_lt)
    println("  Saved figE_forecast_ode")

    plot_event_forecast_heatmap(
        sde.t_assim_dense, sde.t_forecast,
        event_times, future_event_times,
        sde.p_event_assimilation, sde.p_event_forecast,
        sde.mean_x1_assim, sde.std_x1_assim,
        sde.mean_x1_forecast, sde.std_x1_forecast,
        sde.x1_true_assim, sde.x1_true_forecast,
        σ_climate, sde.T_skill_horizon;
        t_assim=sde.t_assim_dense,
        title="SDE(x₁) truth",
        outpath=joinpath(FIGURES_DIR, "figE_forecast_sde.png"),
        max_lead_time=max_lt)
    println("  Saved figE_forecast_sde")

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
            title="SDE(x₂x₃) truth",
            outpath=joinpath(FIGURES_DIR, "figE_forecast_sde_x23.png"),
            max_lead_time=max_lt)
        println("  Saved figE_forecast_sde_x23")
    end

    all_horizons = [ode.T_skill_horizon, sde.T_skill_horizon]
    !isnothing(sde_x23) && push!(all_horizons, sde_x23.T_skill_horizon)

    # plot_event_forecast_comparison(
    #     ode, sde, event_times, future_event_times, σ_climate;
    #     sde_x23_data=sde_x23,
    #     outpath=joinpath(FIGURES_DIR, "figE_forecast_comparison.png"),
    #     max_lead_time=maximum(all_horizons))
    # println("  Saved figE_forecast_comparison")

    # plot_forecast_skill_horizon(
    #     ode.T_skill_horizon, sde.T_skill_horizon, lyapunov_time;
    #     sde_x23_T=!isnothing(sde_x23) ? sde_x23.T_skill_horizon : nothing,
    #     outpath=joinpath(FIGURES_DIR, "figE_forecast_skill_horizon.png"))
    # println("  Saved figE_forecast_skill_horizon")

    close(d)
end

# ═══════════════════════════════════════════════════════════════════════════════
# Extension: Bifurcation diagram
# ═══════════════════════════════════════════════════════════════════════════════
let data_file = joinpath(DATA_DIR, "bifurcation.jld2")
    if !isfile(data_file)
        println("Skipping Bifurcation: bifurcation.jld2 not found")
        return
    end
    println("Plotting Extension — Bifurcation...")
    d = jldopen(data_file, "r")
    plot_bifurcation(d["kappa_prime_vals"], d["maxima_by_kappa"];
        κ_default=0.8544,
        outpath=joinpath(FIGURES_DIR, "figE1_bifurcation.png"))
    println("  Saved figE1")
    close(d)
end

# # ═══════════════════════════════════════════════════════════════════════════════
# # Extension: Predictability horizon
# # ═══════════════════════════════════════════════════════════════════════════════
# let data_file = joinpath(DATA_DIR, "predictability.jld2")
#     if !isfile(data_file)
#         println("Skipping Predictability: predictability.jld2 not found")
#         return
#     end
#     println("Plotting Extension — Predictability...")
#     d = jldopen(data_file, "r")
#     plot_predictability(d["t_vals"], d["entropy_vals"], d["λ₁"], d["H_climate"];
#         outpath=joinpath(FIGURES_DIR, "figE3_predictability.png"))
#     println("  Saved figE3")
#     close(d)
# end

# # ═══════════════════════════════════════════════════════════════════════════════
# # Extension: Interval sensitivity
# # ═══════════════════════════════════════════════════════════════════════════════
# let data_file = joinpath(DATA_DIR, "interval_sensitivity.jld2")
#     if !isfile(data_file)
#         println("Skipping Interval Sensitivity: interval_sensitivity.jld2 not found")
#         return
#     end
#     println("Plotting Extension — Interval sensitivity...")
#     d = jldopen(data_file, "r")
#     plot_interval_sensitivity(
#         d["dt_obs_values"], d["tau_L"],
#         d["grid_rmse"], d["enkf_rmse"],
#         d["grid_spread"], d["enkf_spread"],
#         d["grid_zstd"], d["enkf_zstd"];
#         outpath=joinpath(FIGURES_DIR, "fig6_interval_sensitivity.png"))
#     println("  Saved fig6_interval_sensitivity")
#     close(d)
# end

# # ═══════════════════════════════════════════════════════════════════════════════
# # Extension: KL comparison (det vs SDE on same axes)
# # ═══════════════════════════════════════════════════════════════════════════════
# let det_file = joinpath(DATA_DIR, "bayes_det.jld2")
#     sde_file = joinpath(DATA_DIR, "bayes_sde.jld2")
#     x23_file = joinpath(DATA_DIR, "bayes_sde_x23.jld2")
#     if !isfile(det_file) || !isfile(sde_file)
#         println("Skipping KL comparison: need both bayes_det.jld2 and bayes_sde.jld2")
#         return
#     end
#     println("Plotting Extension — KL comparison...")
#
#     d_det = jldopen(det_file, "r")
#     d_sde = jldopen(sde_file, "r")
#
#     t_obs_det = d_det["t_obs"]
#     t_obs_sde = d_sde["t_obs_abs"]
#     kl_det = d_det["kl_hist"]
#     kl_sde = d_sde["kl_hist"]
#
#     fig = Figure(; size=(SpringSlider.PDF_COL, round(Int, SpringSlider.PDF_COL * 450 / 1000)), fontsize=SpringSlider.FONT_SIZE)
#     ax = Axis(fig[1, 1];
#         xlabel="Observation time  t",
#         ylabel="D_KL(post ‖ prior)  [x₁ marginal]",
#         title="Per-step information gain: det. vs SDE truth")
#     lines!(ax, t_obs_det, kl_det; color=(:royalblue, 0.5), linewidth=1.5)
#     scatter!(ax, t_obs_det, kl_det; color=:royalblue, markersize=7, label="Det. truth")
#     lines!(ax, t_obs_sde, kl_sde; color=(:crimson, 0.5), linewidth=1.5)
#     scatter!(ax, t_obs_sde, kl_sde; color=:crimson, markersize=7, label="SDE(x₁) truth")
#
#     if isfile(x23_file)
#         d_x23 = jldopen(x23_file, "r")
#         t_obs_x23 = d_x23["t_obs_abs"]
#         kl_x23 = d_x23["kl_hist"]
#         lines!(ax, t_obs_x23, kl_x23; color=(:forestgreen, 0.5), linewidth=1.5)
#         scatter!(ax, t_obs_x23, kl_x23; color=:forestgreen, markersize=7, label="SDE(x₂x₃) truth")
#         close(d_x23)
#     end
#
#     axislegend(ax; position=:lt)
#     save_figure(fig, joinpath(FIGURES_DIR, "figE2c_kl_comparison.png"))
#     println("  Saved figE2c")
#
#     close(d_det)
#     close(d_sde)
# end

println("\n=== All figures done! ===")
