"""
Generate all figures from pre-computed data files.

Run after compute.jl:
  julia --project plot.jl
  julia --project plot.jl --data-path=data/old

Reads:  <data-path>/*.jld2   (default: data/)
Writes: figures/*.png  (quick-view)
        report/figures/*.pdf  (for LaTeX)
"""

using JLD2, Statistics, LinearAlgebra, Random
using CairoMakie

include("src/SpringSlider.jl")
using .SpringSlider
include("params.jl")

# ── Parse --data-path=<dir> from ARGS ────────────────────────────────────────
let data_arg = filter(a -> startswith(a, "--data-path="), ARGS)
    _data_rel = isempty(data_arg) ? "data" : split(data_arg[1], "="; limit=2)[2]
    global const DATA_DIR = isabspath(_data_rel) ? _data_rel : joinpath(@__DIR__, _data_rel)
end

const FIGURES_DIR = joinpath(@__DIR__, "..", "figures")
const PDF_DIR     = joinpath(@__DIR__, "..", "report", "figures")

mkpath(FIGURES_DIR)
mkpath(PDF_DIR)
set_pdf_dir(PDF_DIR)

# Archive existing figures before regenerating
let old_fig = joinpath(FIGURES_DIR, "old"), old_pdf = joinpath(PDF_DIR, "old")
    mkpath(old_fig); mkpath(old_pdf)
    for f in readdir(FIGURES_DIR; join=true)
        endswith(f, ".png") && mv(f, joinpath(old_fig, basename(f)); force=true)
    end
    for f in readdir(PDF_DIR; join=true)
        endswith(f, ".pdf") && mv(f, joinpath(old_pdf, basename(f)); force=true)
    end
    println("Reading data from: $DATA_DIR")
    println("Archived existing figures to figures/old/ and report/figures/old/")
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 1 — Deterministic analysis
# ─────────────────────────────────────────────────────────────────────────────
function plot_section_1_deterministic()::Bool
    data_file = joinpath(DATA_DIR, "deterministic.jld2")
    if !isfile(data_file)
        println("Skipping Section 1: deterministic.jld2 not found")
        return false
    end
    println("Plotting Section 1 — Deterministic analysis...")
    d = jldopen(data_file, "r")

    plot_timeseries(d["t"], d["x"];
        outpath=joinpath(FIGURES_DIR, "fig1a_timeseries.png"))
    plot_attractor(d["x"];
        outpath=joinpath(FIGURES_DIR, "fig1b_attractor.png"))
    println("  Saved fig1a, fig1b")

    plot_correlation_dim(d["logε_tw"], d["logC_tw"], get(d, "slope_region_tw", nothing), d["d₂_tw"];
        local_slope=get(d, "local_slope_tw", nothing),
        theiler=d["T_theiler"],
        outpath=joinpath(FIGURES_DIR, "fig2a_corrDim_theiler.png"))
    plot_correlation_dim(d["logε_no"], d["logC_no"], get(d, "slope_region_no", nothing), d["d₂_no"];
        local_slope=get(d, "local_slope_no", nothing),
        theiler=0,
        outpath=joinpath(FIGURES_DIR, "fig2b_corrDim_noTheiler.png"))
    println("  Saved fig2a, fig2b")

    if haskey(d, "T_theiler_efold")
        dt = d["t"][2] - d["t"][1]
        T_zero, T_efold = d["T_theiler"], d["T_theiler_efold"]
        plot_autocorr(d["x"][1, :], dt;
            theiler_zero=T_zero, theiler_efold=T_efold,
            outpath=joinpath(FIGURES_DIR, "figE_autocorr.png"))
        # The sweep ran on 5000 evenly spaced points, so each window step spans `stride` samples
        stride = haskey(d, "theiler_sweep_stride") ? d["theiler_sweep_stride"] :
            (length(d["t"]) - 1) / (5000 - 1)
        plot_theiler_sweep(d["theiler_sweep_vals"] .* (stride * dt), d["d2_sweep"],
            haskey(d, "d2_se_sweep") ? d["d2_se_sweep"] : nothing;
            theiler_zero=T_zero * dt, theiler_efold=T_efold * dt, τ_L=1 / d["λ"][1],
            outpath=joinpath(FIGURES_DIR, "figE_theiler_sweep.png"))
        println("  Saved figE_autocorr, figE_theiler_sweep")
    end

    long = joinpath(DATA_DIR, "dimension_long.jld2")
    if isfile(long)
        l = load(long)
        old = (0.076, 0.532)       # range fitted by the submitted pipeline
        in_old = findall(ε -> old[1] * 0.98 <= ε <= old[2] * 1.02, l["ε"])
        d_old = dimension_fit(l["ε"], l["counts"], l["pairs"], in_old)
        plot_local_slope(l["ε"], l["slope"], l["se"];
            fits=[(l["fit"]..., l["d₂"], COLOR_ODE, "fit used here: d₂ = $(round(l["d₂"], digits=3))"),
                (old..., d_old, COLOR_SDE, "submitted fit: d₂ = $(round(d_old, digits=3))")],
            outpath=joinpath(FIGURES_DIR, "figE_local_slope.png"))
        println("  Saved figE_local_slope")
    end

    close(d)
    return true
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 2 — SDE ensemble analysis
# ─────────────────────────────────────────────────────────────────────────────
function plot_section_2_sde()::Bool
    data_file = joinpath(DATA_DIR, "sde_ensembles.jld2")
    det_file  = joinpath(DATA_DIR, "deterministic.jld2")
    if !isfile(data_file)
        println("Skipping Section 2: sde_ensembles.jld2 not found")
        return false
    end
    println("Plotting Section 2 — SDE analysis...")
    d = jldopen(data_file, "r")

    t_sde        = d["t_sde"]
    σ_VALS       = d["σ_vals"]
    ensemble_x1  = d["ensemble_x1"]
    intervals_det = d["intervals_det"]
    intervals_sde = d["intervals_sde"]

    t_det = jldopen(det_file, "r") do f; f["t"]; end
    x_det = jldopen(det_file, "r") do f; f["x"]; end
    idx_start = findfirst(t_det .>= T_SDE_START)
    x_det_sde_window = x_det[1, idx_start:idx_start+length(t_sde)-1]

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

# ─────────────────────────────────────────────────────────────────────────────
# Section 3 — Bayesian DA: deterministic truth
# ─────────────────────────────────────────────────────────────────────────────
function plot_section_3_bayes_det(; shared_ylims=nothing)::Bool
    data_file = joinpath(DATA_DIR, "bayes_det.jld2")
    if !isfile(data_file)
        println("Skipping Section 3: bayes_det.jld2 not found")
        return false
    end
    println("Plotting Section 3 — Bayesian DA (deterministic truth)...")
    d = jldopen(data_file, "r")

    if haskey(d, "post_marg_dense") && haskey(d, "smoother_marginals")
        kw4 = (title="Deterministic truth",
               t_prior=d["t_prior_dense"], t_post=d["t_post_dense"],
               det_line=(d["det_window_t"], d["det_window_x1"]),
               truth_color=COLOR_ODE, truth_label="ODE truth",
               shared_ylims=shared_ylims)
        plot_assimilation(d["t_obs"], d["post_marg_dense"], d["smoother_marginals"],
            d["x1_nodes"], d["y_obs"];
            outpath=joinpath(FIGURES_DIR, "fig4_bayes_det_assimilation.png"), kw4...)
        plot_assimilation_lines(d["t_obs"], d["post_marg_dense"], d["smoother_marginals"],
            d["x1_nodes"], d["y_obs"];
            outpath=joinpath(FIGURES_DIR, "fig4_bayes_det_assimilation_lines.png"), kw4...)
        println("  Saved fig4")

        if haskey(d, "post_marg_x2_dense") && haskey(d, "smoother_marg_x2")
            kw4x = (title="Deterministic truth",
                    t_prior=d["t_prior_dense"], t_post=d["t_post_dense"],
                    det_line=(d["det_window_t"], d["det_window_x1"]),
                    truth_color=COLOR_ODE, truth_label="ODE truth",
                    shared_ylims_x1=shared_ylims)
            plot_assimilation_x123(d["t_obs"],
                d["post_marg_dense"],    d["smoother_marginals"],
                d["post_marg_x2_dense"], d["smoother_marg_x2"],
                d["post_marg_x3_dense"], d["smoother_marg_x3"],
                d["x1_nodes"], d["x2_nodes"], d["x3_nodes"], d["y_obs"];
                outpath=joinpath(FIGURES_DIR, "fig4_bayes_det_assimilation_x123.png"), kw4x...)
            plot_assimilation_lines_x123(d["t_obs"],
                d["post_marg_dense"],    d["smoother_marginals"],
                d["post_marg_x2_dense"], d["smoother_marg_x2"],
                d["post_marg_x3_dense"], d["smoother_marg_x3"],
                d["x1_nodes"], d["x2_nodes"], d["x3_nodes"], d["x_true_obs"], d["y_obs"];
                outpath=joinpath(FIGURES_DIR, "fig4_bayes_det_assimilation_lines_x123.png"), kw4x...)
            println("  Saved fig4_x123")
        end
    end

    close(d)
    return true
end

# ─────────────────────────────────────────────────────────────────────────────
# Section 4 — Bayesian DA: SDE truth (x₁ and x₂x₃) + cross-case plots
# ─────────────────────────────────────────────────────────────────────────────
function plot_section_4_bayes_sde(; shared_ylims=nothing)::Bool
    data_file     = joinpath(DATA_DIR, "bayes_sde.jld2")
    det_bayes_file = joinpath(DATA_DIR, "bayes_det.jld2")
    x23_file      = joinpath(DATA_DIR, "bayes_sde_x23.jld2")
    if !isfile(data_file)
        println("Skipping Section 4: bayes_sde.jld2 not found")
        return false
    end
    println("Plotting Section 4 — Bayesian DA (SDE truth)...")
    d = jldopen(data_file, "r")

    if haskey(d, "post_marg_dense") && haskey(d, "smoother_marginals")
        sde_line = haskey(d, "t_sde_dense") ? (d["t_sde_dense"], d["x1_sde_dense"]) : nothing
        kw5 = (title="SDE(x₁) truth, det. model",
               t_prior=d["t_prior_dense"], t_post=d["t_post_dense"],
               det_line=(d["det_window_t"], d["det_window_x1"]),
               sde_line=sde_line, truth_color=COLOR_SDE, truth_label="SDE(x₁) truth",
               shared_ylims=shared_ylims)
        plot_assimilation(d["t_obs_abs"], d["post_marg_dense"], d["smoother_marginals"],
            d["x1_nodes"], d["y_obs_sde"];
            outpath=joinpath(FIGURES_DIR, "fig5_bayes_sde_assimilation.png"), kw5...)
        plot_assimilation_lines(d["t_obs_abs"], d["post_marg_dense"], d["smoother_marginals"],
            d["x1_nodes"], d["y_obs_sde"];
            outpath=joinpath(FIGURES_DIR, "fig5_bayes_sde_assimilation_lines.png"), kw5...)
        println("  Saved fig5")

        if haskey(d, "post_marg_x2_dense") && haskey(d, "smoother_marg_x2")
            kw5x123 = (title="SDE(x₁) truth, det. model",
                       t_prior=d["t_prior_dense"], t_post=d["t_post_dense"],
                       det_line=(d["det_window_t"], d["det_window_x1"]),
                       sde_line=sde_line, truth_color=COLOR_SDE, truth_label="SDE(x₁) truth",
                       shared_ylims_x1=shared_ylims)
            plot_assimilation_x123(d["t_obs_abs"],
                d["post_marg_dense"],    d["smoother_marginals"],
                d["post_marg_x2_dense"], d["smoother_marg_x2"],
                d["post_marg_x3_dense"], d["smoother_marg_x3"],
                d["x1_nodes"], d["x2_nodes"], d["x3_nodes"], d["y_obs_sde"];
                outpath=joinpath(FIGURES_DIR, "fig5_bayes_sde_assimilation_x123.png"), kw5x123...)
            plot_assimilation_lines_x123(d["t_obs_abs"],
                d["post_marg_dense"],    d["smoother_marginals"],
                d["post_marg_x2_dense"], d["smoother_marg_x2"],
                d["post_marg_x3_dense"], d["smoother_marg_x3"],
                d["x1_nodes"], d["x2_nodes"], d["x3_nodes"], d["x_sde_at_obs"], d["y_obs_sde"];
                outpath=joinpath(FIGURES_DIR, "fig5_bayes_sde_assimilation_lines_x123.png"), kw5x123...)
            println("  Saved fig5_x123")
        end
    end

    d_x23 = isfile(x23_file) ? jldopen(x23_file, "r") : nothing
    if !isnothing(d_x23)
        println("  Plotting Section 4b — Bayesian DA (SDE x₂x₃ truth)...")
        if haskey(d_x23, "post_marg_dense") && haskey(d_x23, "smoother_marginals")
            x23_sde_line = haskey(d_x23, "t_sde_dense") ? (d_x23["t_sde_dense"], d_x23["x1_sde_dense"]) : nothing
            kw5x = (title="SDE(x₂x₃) truth, det. model",
                    t_prior=d_x23["t_prior_dense"], t_post=d_x23["t_post_dense"],
                    det_line=(d_x23["det_window_t"], d_x23["det_window_x1"]),
                    sde_line=x23_sde_line, truth_color=COLOR_SDE_X23, truth_label="SDE(x₂x₃) truth",
                    shared_ylims=shared_ylims)
            plot_assimilation(d_x23["t_obs_abs"], d_x23["post_marg_dense"], d_x23["smoother_marginals"],
                d_x23["x1_nodes"], d_x23["y_obs_sde"];
                outpath=joinpath(FIGURES_DIR, "fig5_bayes_sde_x23_assimilation.png"), kw5x...)
            plot_assimilation_lines(d_x23["t_obs_abs"], d_x23["post_marg_dense"], d_x23["smoother_marginals"],
                d_x23["x1_nodes"], d_x23["y_obs_sde"];
                outpath=joinpath(FIGURES_DIR, "fig5_bayes_sde_x23_assimilation_lines.png"), kw5x...)
            println("  Saved fig5_bayes_sde_x23_assimilation")

            if haskey(d_x23, "post_marg_x2_dense") && haskey(d_x23, "smoother_marg_x2")
                kw5x_x123 = (title="SDE(x₂x₃) truth, det. model",
                             t_prior=d_x23["t_prior_dense"], t_post=d_x23["t_post_dense"],
                             det_line=(d_x23["det_window_t"], d_x23["det_window_x1"]),
                             sde_line=x23_sde_line, truth_color=COLOR_SDE_X23, truth_label="SDE(x₂x₃) truth",
                             shared_ylims_x1=shared_ylims)
                plot_assimilation_x123(d_x23["t_obs_abs"],
                    d_x23["post_marg_dense"],    d_x23["smoother_marginals"],
                    d_x23["post_marg_x2_dense"], d_x23["smoother_marg_x2"],
                    d_x23["post_marg_x3_dense"], d_x23["smoother_marg_x3"],
                    d_x23["x1_nodes"], d_x23["x2_nodes"], d_x23["x3_nodes"], d_x23["y_obs_sde"];
                    outpath=joinpath(FIGURES_DIR, "fig5_bayes_sde_x23_assimilation_x123.png"), kw5x_x123...)
                plot_assimilation_lines_x123(d_x23["t_obs_abs"],
                    d_x23["post_marg_dense"],    d_x23["smoother_marginals"],
                    d_x23["post_marg_x2_dense"], d_x23["smoother_marg_x2"],
                    d_x23["post_marg_x3_dense"], d_x23["smoother_marg_x3"],
                    d_x23["x1_nodes"], d_x23["x2_nodes"], d_x23["x3_nodes"], d_x23["x_sde_at_obs"], d_x23["y_obs_sde"];
                    outpath=joinpath(FIGURES_DIR, "fig5_bayes_sde_x23_assimilation_lines_x123.png"), kw5x_x123...)
                println("  Saved fig5_bayes_sde_x23_assimilation_x123")
            end
        end
    end

    if isfile(det_bayes_file)
        d_det = jldopen(det_bayes_file, "r")
        skill_det       = d_det["skill_det"]
        skill_sde       = d["skill_sde"]
        skill_smooth_det = haskey(d_det, "skill_smooth_det") ? d_det["skill_smooth_det"] : nothing
        skill_smooth_sde = haskey(d, "skill_smooth_sde") ? d["skill_smooth_sde"] : nothing
        skill_x23       = !isnothing(d_x23) ? d_x23["skill_sde"] : nothing
        skill_smooth_x23 = !isnothing(d_x23) && haskey(d_x23, "skill_smooth_sde") ? d_x23["skill_smooth_sde"] : nothing

        if haskey(d, "z_scores_sde") && haskey(d_det, "z_scores_det")
            z_post_x23   = !isnothing(d_x23) && haskey(d_x23, "z_scores_sde") ? d_x23["z_scores_sde"] : nothing
            z_smooth_x23 = !isnothing(d_x23) && haskey(d_x23, "z_scores_smooth_sde") ? d_x23["z_scores_smooth_sde"] : nothing
            z_prior_x23  = !isnothing(d_x23) && haskey(d_x23, "z_scores_prior_sde") ? d_x23["z_scores_prior_sde"] : nothing

            plot_zscore_kde(
                d_det["z_scores_det"], d["z_scores_sde"],
                d_det["z_scores_smooth_det"], d["z_scores_smooth_sde"];
                z_post_sde_x23=z_post_x23, z_smooth_sde_x23=z_smooth_x23,
                outpath=joinpath(FIGURES_DIR, "fig7_zscore_kde.png"))
            println("  Saved fig7")

            plot_zscore_kde_facet(
                d_det["z_scores_det"], d["z_scores_sde"],
                d_det["z_scores_smooth_det"], d["z_scores_smooth_sde"];
                z_post_sde_x23=z_post_x23, z_smooth_sde_x23=z_smooth_x23,
                outpath=joinpath(FIGURES_DIR, "fig7_zscore_kde_facet.png"))
            println("  Saved fig7_facet")

            plot_zscore_skill_facet(
                d_det["z_scores_det"], d["z_scores_sde"],
                d_det["z_scores_smooth_det"], d["z_scores_smooth_sde"],
                skill_det, skill_sde, skill_smooth_det, skill_smooth_sde;
                z_post_sde_x23=z_post_x23, z_smooth_sde_x23=z_smooth_x23,
                skill_sde_x23=skill_x23, skill_smooth_sde_x23=skill_smooth_x23,
                outpath=joinpath(FIGURES_DIR, "fig7_zscore_skill_facet.png"))
            println("  Saved fig7_skill_facet")

            plot_zscore_sq_kde(
                d_det["z_scores_det"], d["z_scores_sde"],
                d_det["z_scores_smooth_det"], d["z_scores_smooth_sde"];
                z_post_sde_x23=z_post_x23, z_smooth_sde_x23=z_smooth_x23,
                outpath=joinpath(FIGURES_DIR, "fig7_zscore_sq_kde.png"))
            println("  Saved fig7_sq")
        end

        plot_tracking_skill(skill_det, skill_sde;
            skill_sde_x23=skill_x23,
            outpath=joinpath(FIGURES_DIR, "fig6_tracking_skill.png"))
        println("  Saved fig6_tracking_skill")

        # ── PIT + Talagrand rank histogram ──────────────────────────────────
        has_marg_det = haskey(d_det, "post_marg_hist") && haskey(d_det, "smoother_marginals") && haskey(d_det, "t_post_dense")
        has_marg_sde = haskey(d, "post_marg_hist") && haskey(d, "smoother_marginals") && haskey(d, "t_post_dense")
        has_marg_x23 = !isnothing(d_x23) && haskey(d_x23, "post_marg_hist") && haskey(d_x23, "smoother_marginals") && haskey(d_x23, "t_post_dense")
        if has_marg_det && has_marg_sde && has_marg_x23
            # Helper: extract smoother marginals at observation times from dense array
            function _smooth_at_obs(smooth_dense, t_dense, t_obs)
                [smooth_dense[argmin(abs.(t_dense .- t))] for t in t_obs]
            end
            filt_marg_det   = d_det["post_marg_hist"]
            filt_marg_sde   = d["post_marg_hist"]
            filt_marg_x23   = d_x23["post_marg_hist"]
            smooth_marg_det = _smooth_at_obs(d_det["smoother_marginals"], d_det["t_post_dense"], d_det["t_obs"])
            smooth_marg_sde = _smooth_at_obs(d["smoother_marginals"],     d["t_post_dense"],     d["t_obs_abs"])
            smooth_marg_x23 = _smooth_at_obs(d_x23["smoother_marginals"], d_x23["t_post_dense"], d_x23["t_obs_abs"])
            x1_true_det = d_det["x_true_obs"][1, :]
            x1_true_sde = d["x_sde_at_obs"][1, :]
            x1_true_x23 = d_x23["x_sde_at_obs"][1, :]
            plot_pit_rank_facet(
                filt_marg_det,   filt_marg_sde,   filt_marg_x23,
                smooth_marg_det, smooth_marg_sde, smooth_marg_x23,
                d_det["x1_nodes"], d["x1_nodes"], d_x23["x1_nodes"],
                x1_true_det, x1_true_sde, x1_true_x23,
                d_det["z_scores_det"], d["z_scores_sde"], d_x23["z_scores_sde"],
                d_det["z_scores_smooth_det"], d["z_scores_smooth_sde"], d_x23["z_scores_smooth_sde"];
                outpath=joinpath(FIGURES_DIR, "fig8_pit_rank.png"))
            println("  Saved fig8_pit_rank")
        end

        # ── Smoother comparison: capped vs uncapped ─────────────────────────
        has_unc_det = haskey(d_det, "z_scores_smooth_unc_det")
        has_unc_sde = haskey(d, "z_scores_smooth_unc_sde")
        has_unc_x23 = !isnothing(d_x23) && haskey(d_x23, "z_scores_smooth_unc_sde")
        if has_unc_det && has_unc_sde && has_unc_x23
            z_cap_det  = d_det["z_scores_smooth_det"]
            z_unc_det  = d_det["z_scores_smooth_unc_det"]
            sk_cap_det = d_det["skill_smooth_det"]
            sk_unc_det = d_det["skill_smooth_unc_det"]
            z_cap_sde  = d["z_scores_smooth_sde"]
            z_unc_sde  = d["z_scores_smooth_unc_sde"]
            sk_cap_sde = d["skill_smooth_sde"]
            sk_unc_sde = d["skill_smooth_unc_sde"]
            z_cap_x23  = d_x23["z_scores_smooth_sde"]
            z_unc_x23  = d_x23["z_scores_smooth_unc_sde"]
            sk_cap_x23 = d_x23["skill_smooth_sde"]
            sk_unc_x23 = d_x23["skill_smooth_unc_sde"]
            plot_smoother_comparison_all(
                z_cap_det, z_unc_det, sk_cap_det, sk_unc_det,
                z_cap_sde, z_unc_sde, sk_cap_sde, sk_unc_sde,
                z_cap_x23, z_unc_x23, sk_cap_x23, sk_unc_x23;
                outpath=joinpath(FIGURES_DIR, "figE_smoother_comparison.png"))
            println("  Saved figE_smoother_comparison")
        end

        close(d_det)
    end

    !isnothing(d_x23) && close(d_x23)
    close(d)
    return true
end

# ─────────────────────────────────────────────────────────────────────────────
# Extension — Event forecasting
# ─────────────────────────────────────────────────────────────────────────────

"""
Noisy x₁ observations of a forecast case. Uses `<prefix>_y_obs` if it was saved; otherwise
rebuilds them as compute.jl stage 4 does (saved truth at the observation times plus the
same seeded noise).
"""
function event_observations(d, prefix, seed_offset)
    haskey(d, "$(prefix)_y_obs") && return d["$(prefix)_y_obs"]
    t_obs, t_dense = d["t_obs_all"], d["$(prefix)_t_assim_dense"]
    truth = d["$(prefix)_x1_true_assim"][[argmin(abs.(t_dense .- t)) for t in t_obs]]
    return truth .+ σ_OBS .* randn(MersenneTwister(RNG_SEED_EVENT_OBS + seed_offset), length(t_obs))
end

function plot_section_5_event_forecast()::Bool
    data_file = joinpath(DATA_DIR, "event_forecast.jld2")
    if !isfile(data_file)
        println("Skipping Event Forecasting: event_forecast.jld2 not found")
        return false
    end
    println("Plotting Extension — Event forecasting...")
    d = jldopen(data_file, "r")

    event_times        = d["event_times"]
    future_event_times = d["future_event_times"]
    σ_climate          = d["σ_climate"]
    lyapunov_time      = d["lyapunov_time"]

    x1f_nodes = haskey(d, "x1f_nodes") ? d["x1f_nodes"] : Float64[]

    ode = (
        t_assim_dense=d["ode_t_assim_dense"], t_forecast=d["ode_t_forecast"],
        p_event_assimilation=d["ode_p_event_assim"], p_event_forecast=d["ode_p_event_forecast"],
        mean_x1_assim=d["ode_mean_x1_assim"], std_x1_assim=d["ode_std_x1_assim"],
        mean_x1_forecast=d["ode_mean_x1_forecast"], std_x1_forecast=d["ode_std_x1_forecast"],
        x1_true_assim=d["ode_x1_true_assim"], x1_true_forecast=d["ode_x1_true_forecast"],
        T_skill_horizon=d["ode_T_skill_horizon"], T_coverage=get(d, "ode_T_coverage", 0.0),
        t_true_hires=Float64[], x1_true_hires=Float64[], t_obs_all=d["t_obs_all"],
        y_obs_all=event_observations(d, "ode", 0),
        marg_x1_forecast=haskey(d, "ode_marg_x1_forecast") ? d["ode_marg_x1_forecast"] : Vector{Float64}[],
        x1f_nodes=x1f_nodes,
        marg_x1_assim=haskey(d, "ode_marg_x1_assim") ? d["ode_marg_x1_assim"] : Vector{Float64}[],
        t_marg_assim=haskey(d, "ode_t_marg_assim") ? d["ode_t_marg_assim"] : Float64[],
        x1n_nodes=haskey(d, "ode_x1n_nodes") ? d["ode_x1n_nodes"] : x1f_nodes,
    )
    sde = (
        t_assim_dense=d["sde_t_assim_dense"], t_forecast=d["sde_t_forecast"],
        p_event_assimilation=d["sde_p_event_assim"], p_event_forecast=d["sde_p_event_forecast"],
        mean_x1_assim=d["sde_mean_x1_assim"], std_x1_assim=d["sde_std_x1_assim"],
        mean_x1_forecast=d["sde_mean_x1_forecast"], std_x1_forecast=d["sde_std_x1_forecast"],
        x1_true_assim=d["sde_x1_true_assim"], x1_true_forecast=d["sde_x1_true_forecast"],
        T_skill_horizon=d["sde_T_skill_horizon"], T_coverage=get(d, "sde_T_coverage", 0.0),
        t_true_hires=Float64[], x1_true_hires=Float64[], t_obs_all=d["t_obs_all"],
        y_obs_all=event_observations(d, "sde", 1),
        marg_x1_forecast=haskey(d, "sde_marg_x1_forecast") ? d["sde_marg_x1_forecast"] : Vector{Float64}[],
        x1f_nodes=x1f_nodes,
        marg_x1_assim=haskey(d, "sde_marg_x1_assim") ? d["sde_marg_x1_assim"] : Vector{Float64}[],
        t_marg_assim=haskey(d, "sde_t_marg_assim") ? d["sde_t_marg_assim"] : Float64[],
        x1n_nodes=get(d, "x1_nodes", x1f_nodes),
    )
    sde_x23 = haskey(d, "sde_x23_t_forecast") ? (
        t_assim_dense=d["sde_x23_t_assim_dense"], t_forecast=d["sde_x23_t_forecast"],
        p_event_assimilation=d["sde_x23_p_event_assim"], p_event_forecast=d["sde_x23_p_event_forecast"],
        mean_x1_assim=d["sde_x23_mean_x1_assim"], std_x1_assim=d["sde_x23_std_x1_assim"],
        mean_x1_forecast=d["sde_x23_mean_x1_forecast"], std_x1_forecast=d["sde_x23_std_x1_forecast"],
        x1_true_assim=d["sde_x23_x1_true_assim"], x1_true_forecast=d["sde_x23_x1_true_forecast"],
        T_skill_horizon=d["sde_x23_T_skill_horizon"], T_coverage=get(d, "sde_x23_T_coverage", 0.0),
        t_true_hires=Float64[], x1_true_hires=Float64[], t_obs_all=d["t_obs_all"],
        y_obs_all=event_observations(d, "sde_x23", 2),
        marg_x1_forecast=haskey(d, "sde_x23_marg_x1_forecast") ? d["sde_x23_marg_x1_forecast"] : Vector{Float64}[],
        x1f_nodes=x1f_nodes,
        marg_x1_assim=haskey(d, "sde_x23_marg_x1_assim") ? d["sde_x23_marg_x1_assim"] : Vector{Float64}[],
        t_marg_assim=haskey(d, "sde_x23_t_marg_assim") ? d["sde_x23_t_marg_assim"] : Float64[],
        x1n_nodes=get(d, "x1_nodes", x1f_nodes),
    ) : nothing

    max_lt = 400.0

    plot_event_forecast_heatmap(
        ode.t_assim_dense, ode.t_forecast, event_times, future_event_times,
        ode.p_event_assimilation, ode.p_event_forecast,
        ode.mean_x1_assim, ode.std_x1_assim, ode.mean_x1_forecast, ode.std_x1_forecast,
        ode.x1_true_assim, ode.x1_true_forecast, σ_climate, ode.T_skill_horizon;
        t_assim=ode.t_assim_dense, title="ODE truth (matched)",
        outpath=joinpath(FIGURES_DIR, "figE_forecast_ode.png"), max_lead_time=max_lt)
    println("  Saved figE_forecast_ode")

    plot_event_forecast_heatmap(
        sde.t_assim_dense, sde.t_forecast, event_times, future_event_times,
        sde.p_event_assimilation, sde.p_event_forecast,
        sde.mean_x1_assim, sde.std_x1_assim, sde.mean_x1_forecast, sde.std_x1_forecast,
        sde.x1_true_assim, sde.x1_true_forecast, σ_climate, sde.T_skill_horizon;
        t_assim=sde.t_assim_dense, title="SDE(x₁) truth",
        outpath=joinpath(FIGURES_DIR, "figE_forecast_sde.png"), max_lead_time=max_lt)
    println("  Saved figE_forecast_sde")

    if !isnothing(sde_x23)
        plot_event_forecast_heatmap(
            sde_x23.t_assim_dense, sde_x23.t_forecast, event_times, future_event_times,
            sde_x23.p_event_assimilation, sde_x23.p_event_forecast,
            sde_x23.mean_x1_assim, sde_x23.std_x1_assim, sde_x23.mean_x1_forecast, sde_x23.std_x1_forecast,
            sde_x23.x1_true_assim, sde_x23.x1_true_forecast, σ_climate, sde_x23.T_skill_horizon;
            t_assim=sde_x23.t_assim_dense, title="SDE(x₂x₃) truth",
            outpath=joinpath(FIGURES_DIR, "figE_forecast_sde_x23.png"), max_lead_time=max_lt)
        println("  Saved figE_forecast_sde_x23")
    end

    all_horizons = [ode.T_skill_horizon, sde.T_skill_horizon]
    !isnothing(sde_x23) && push!(all_horizons, sde_x23.T_skill_horizon)

    plot_event_forecast_comparison(ode, sde, event_times, future_event_times, σ_climate;
        sde_x23_data=sde_x23,
        outpath=joinpath(FIGURES_DIR, "figE_forecast_comparison.png"),
        max_lead_time=max_lt, min_lead_time=-400.0)
    println("  Saved figE_forecast_comparison")

    plot_event_forecast_rmse_comparison(ode, sde, event_times, future_event_times, σ_climate;
        sde_x23_data=sde_x23,
        outpath=joinpath(FIGURES_DIR, "figE_forecast_rmse_comparison.png"),
        max_lead_time=max_lt, min_lead_time=-400.0)
    println("  Saved figE_forecast_rmse_comparison")

    plot_event_forecast_pdf_comparison(ode, sde, event_times, future_event_times, σ_climate;
        sde_x23_data=sde_x23,
        outpath=joinpath(FIGURES_DIR, "figE_forecast_pdf_comparison.png"),
        max_lead_time=max_lt, min_lead_time=-400.0)
    println("  Saved figE_forecast_pdf_comparison")

    plot_event_forecast_pdf_zscore_comparison(ode, sde, event_times, future_event_times, σ_climate;
        sde_x23_data=sde_x23,
        outpath=joinpath(FIGURES_DIR, "figE_forecast_pdf_zscore_comparison.png"),
        max_lead_time=max_lt, min_lead_time=-400.0)
    println("  Saved figE_forecast_pdf_zscore_comparison")

    cov_datasets = [ode, sde]
    cov_labels   = ["ODE truth", "SDE(x₁) truth"]
    cov_colors   = [COLOR_ODE, COLOR_SDE]
    if !isnothing(sde_x23)
        push!(cov_datasets, sde_x23)
        push!(cov_labels, "SDE(x₂x₃) truth")
        push!(cov_colors, COLOR_SDE_X23)
    end
    plot_coverage_zscore(cov_datasets, cov_labels, cov_colors, lyapunov_time;
        outpath=joinpath(FIGURES_DIR, "figE_coverage_zscore.png"))
    println("  Saved figE_coverage_zscore")

    plot_coverage_fraction(cov_datasets, cov_labels, cov_colors, lyapunov_time;
        outpath=joinpath(FIGURES_DIR, "figE_coverage_fraction.png"))
    println("  Saved figE_coverage_fraction")

    close(d)
    return true
end

# ─────────────────────────────────────────────────────────────────────────────
# Extension — Bifurcation diagram
# ─────────────────────────────────────────────────────────────────────────────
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

# ─────────────────────────────────────────────────────────────────────────────
# Extension — Interval sensitivity
# ─────────────────────────────────────────────────────────────────────────────
function plot_section_7_interval_sensitivity()::Bool
    data_file = joinpath(DATA_DIR, "interval_sensitivity.jld2")
    if !isfile(data_file)
        println("Skipping Interval Sensitivity: interval_sensitivity.jld2 not found")
        return false
    end
    println("Plotting Extension — Interval Sensitivity...")
    d = jldopen(data_file, "r")
    plot_interval_sensitivity(d["dt_obs_values"], d["tau_L"],
        d["grid_rmse"], d["grid_spread"], d["grid_zstd"];
        outpath=joinpath(FIGURES_DIR, "figE_interval_sensitivity.png"))
    println("  Saved figE_interval_sensitivity")
    close(d)
    return true
end

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
println("=== Generating Figures ===")

plot_section_1_deterministic()
plot_section_2_sde()

# Compute shared y-limits across all 3 assimilation plots so axes match
assim_ylims = let
    files = [joinpath(DATA_DIR, f) for f in ("bayes_det.jld2", "bayes_sde.jld2", "bayes_sde_x23.jld2")]
    ylo_global, yhi_global = Inf, -Inf
    for fpath in files
        isfile(fpath) || continue
        jldopen(fpath, "r") do d
            nodes = d["x1_nodes"]
            all_marg = Float64[]
            for key in ("post_marg_dense", "smoother_marginals")
                haskey(d, key) || continue
                for m in d[key]
                    append!(all_marg, m)
                end
            end
            isempty(all_marg) && return
            mass = vec(sum(reshape(all_marg, length(nodes), :), dims=2))
            threshold = 0.005 * maximum(mass)
            active = nodes[mass .> threshold]
            isempty(active) && return
            pad = max(0.3 * (active[end] - active[1]), 0.3)
            ylo_global = min(ylo_global, active[1] - pad)
            yhi_global = max(yhi_global, active[end] + pad)
        end
    end
    isinf(ylo_global) ? nothing : (ylo_global, yhi_global)
end

plot_section_3_bayes_det(; shared_ylims=assim_ylims)
plot_section_4_bayes_sde(; shared_ylims=assim_ylims)
plot_section_5_event_forecast()
plot_section_6_bifurcation()
plot_section_7_interval_sensitivity()

println("\n=== All figures done! ===")
