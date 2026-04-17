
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
                                t_dense::Union{Vector{Float64},Nothing}=nothing,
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

        # Ensemble ±1σ band (filter uses t_dense when available; smoother uses t_obs)
        t_band = (row == 1 && !isnothing(t_dense)) ? t_dense : t_obs
        band!(ax, t_band, μ .- σ, μ .+ σ; color=(COLOR_POSTERIOR, 0.3))
        lines!(ax, t_band, μ; color=COLOR_POSTERIOR, linewidth=1.5, label="ensemble mean")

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
                                        t_dense::Union{Vector{Float64},Nothing}=nothing,
                                        outpath=nothing)
    fig = Figure(; size=(PDF_FULL, round(Int, PDF_FULL * 0.45)), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1]; xlabel="t", ylabel="x₁",
              title="Filter vs smoother", xautolimitmargin=(0, 0))

    # Filter band (use t_dense when available for smooth inter-obs curve)
    t_f = isnothing(t_dense) ? t_obs : t_dense
    band!(ax, t_f, filter_mean .- filter_std, filter_mean .+ filter_std;
          color=(COLOR_POSTERIOR, 0.25))
    lines!(ax, t_f, filter_mean; color=COLOR_POSTERIOR, linewidth=1.5,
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
