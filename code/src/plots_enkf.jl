
# ---------------------------------------------------------------------------
# IEnKF assimilation plots — ensemble band variants
# ---------------------------------------------------------------------------

"""
    plot_enkf_assimilation(t_obs, ens_mean_x1, ens_std_x1,
                           ens_smooth_mean, ens_smooth_std,
                           x_true_x1; ...) -> Figure

Two-panel figure:
  Top:    ensemble filter mean ± 1σ band over time, true state overlay.
  Bottom: ensemble smoother mean ± 1σ band over time, true state overlay.
"""
function plot_enkf_assimilation(t_obs::Vector{Float64},
                                ens_mean_x1::Vector{Float64},
                                ens_std_x1::Vector{Float64},
                                ens_smooth_mean::Vector{Float64},
                                ens_smooth_std::Vector{Float64},
                                x_true_x1::Vector{Float64};
                                title::String="",
                                det_line=nothing,
                                sde_line=nothing,
                                truth_color=COLOR_SDE,
                                truth_label::String="truth",
                                y_obs::Union{Vector{Float64},Nothing}=nothing,
                                outpath=nothing)
    title_suffix = isempty(title) ? "" : " — $title"
    fig = Figure(; size=(PDF_FULL, round(Int, PDF_FULL * 2 / 3)), fontsize=FONT_SIZE)

    for (row, (μ, σ, panel_title)) in enumerate([
            (ens_mean_x1, ens_std_x1, "Filter posterior mean ± 1σ$title_suffix"),
            (ens_smooth_mean, ens_smooth_std, "Smoother posterior mean ± 1σ$title_suffix")])

        ax = Axis(fig[row, 1];
                  xlabel="t", ylabel="x₁",
                  title=panel_title,
                  xautolimitmargin=(0, 0))

        # Deterministic reference
        if !isnothing(det_line)
            lines!(ax, det_line[1], det_line[2];
                   color=(:black, 0.5), linewidth=1.0, label="deterministic", linestyle=:dash)
        end

        # SDE or extra reference line
        if !isnothing(sde_line)
            lines!(ax, sde_line[1], sde_line[2];
                   color=(truth_color, 0.7), linewidth=1.0, label="SDE truth")
        end

        # Ensemble ±1σ band
        band!(ax, t_obs, μ .- σ, μ .+ σ; color=(COLOR_POSTERIOR, 0.3))
        lines!(ax, t_obs, μ; color=COLOR_POSTERIOR, linewidth=1.5, label="ensemble mean")

        # True trajectory
        lines!(ax, t_obs, x_true_x1;
               color=truth_color, linewidth=1.2, label=truth_label)

        # Observation scatter
        if !isnothing(y_obs) && row == 1
            scatter!(ax, t_obs, y_obs;
                     color=COLOR_OBS, markersize=4, label="obs")
        end

        axislegend(ax; position=:lt, labelsize=8, framevisible=false)
    end

    !isnothing(outpath) && save_figure(fig, outpath)
    return fig
end

# ---------------------------------------------------------------------------

"""
    plot_enkf_snapshots(ens_post_hist, snap_idx, snap_yobs, snap_true, snap_t;
                        σ_obs, outpath) -> Figure

For each selected step in snap_idx: histogram of ens[1,:] (x₁ distribution),
Gaussian observation likelihood, true x₁ marker.
"""
function plot_enkf_snapshots(ens_post_hist::Vector{Matrix{Float64}},
                              snap_idx::Vector{Int},
                              snap_yobs::Vector{Float64},
                              snap_true::Vector{Float64},
                              snap_t::Vector{Float64};
                              σ_obs::Float64=0.05,
                              outpath=nothing)
    n_snap = length(snap_idx)
    fig = Figure(; size=(PDF_FULL, round(Int, PDF_FULL * n_snap / 3.5)), fontsize=FONT_SIZE)

    for (col, idx) in enumerate(snap_idx)
        ens_x1 = ens_post_hist[idx][1, :]
        y_ob   = snap_yobs[idx]
        x_tr   = snap_true[idx]
        t_n    = snap_t[idx]

        ax = Axis(fig[1, col];
                  xlabel="x₁", title="t = $(round(t_n, digits=1))",
                  yticksvisible=false, yticklabelsvisible=false)

        # Ensemble histogram
        hist!(ax, ens_x1; normalization=:pdf, bins=20,
              color=(COLOR_POSTERIOR, 0.7), label="ensemble")

        # Gaussian observation likelihood
        x_range = range(minimum(ens_x1) - 3σ_obs, maximum(ens_x1) + 3σ_obs, 200)
        like = exp.(-(x_range .- y_ob) .^ 2 ./ (2σ_obs^2)) ./ (σ_obs * sqrt(2π))
        lines!(ax, x_range, like; color=COLOR_OBS, linewidth=1.5, label="obs likelihood")

        # True state
        vlines!(ax, [x_tr]; color=COLOR_TRUTH, linewidth=2, label="truth")

        col == 1 && axislegend(ax; position=:lt, labelsize=7, framevisible=false)
    end

    !isnothing(outpath) && save_figure(fig, outpath)
    return fig
end

# ---------------------------------------------------------------------------

"""
    plot_enkf_smoother_comparison(t_obs,
                                   filter_mean, filter_std,
                                   smooth_mean, smooth_std,
                                   x_true; outpath) -> Figure

Filter vs smoother mean ± 1σ bands overlaid on the true trajectory.
"""
function plot_enkf_smoother_comparison(t_obs::Vector{Float64},
                                        filter_mean::Vector{Float64},
                                        filter_std::Vector{Float64},
                                        smooth_mean::Vector{Float64},
                                        smooth_std::Vector{Float64},
                                        x_true::Vector{Float64};
                                        outpath=nothing)
    fig = Figure(; size=(PDF_FULL, round(Int, PDF_FULL * 0.45)), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1]; xlabel="t", ylabel="x₁",
              title="Filter vs smoother", xautolimitmargin=(0, 0))

    # Filter band
    band!(ax, t_obs, filter_mean .- filter_std, filter_mean .+ filter_std;
          color=(COLOR_POSTERIOR, 0.25))
    lines!(ax, t_obs, filter_mean; color=COLOR_POSTERIOR, linewidth=1.5,
           label="filter mean", linestyle=:dash)

    # Smoother band
    band!(ax, t_obs, smooth_mean .- smooth_std, smooth_mean .+ smooth_std;
          color=(:teal, 0.25))
    lines!(ax, t_obs, smooth_mean; color=:teal, linewidth=1.5,
           label="smoother mean")

    # True state
    lines!(ax, t_obs, x_true; color=COLOR_TRUTH, linewidth=1.2, label="truth")

    axislegend(ax; position=:lt, labelsize=8, framevisible=false)

    !isnothing(outpath) && save_figure(fig, outpath)
    return fig
end
