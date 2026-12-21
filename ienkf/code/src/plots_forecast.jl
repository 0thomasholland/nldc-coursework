# ---------------------------------------------------------------------------
# Sections 5–8: Forecasting, bifurcation, predictability, interval sensitivity
# ---------------------------------------------------------------------------

"""
    plot_interval_sensitivity(dt_obs_vals, tau_L,
                              enkf_rmse, enkf_spread, enkf_zstd;
                              outpath=nothing) -> Figure

Three-panel figure showing IEnKF filter metrics as a function of Δt_obs / τ_L.
"""
function plot_interval_sensitivity(
    dt_obs_vals, tau_L::Real,
    enkf_rmse,
    enkf_spread,
    enkf_zstd;
    outpath=nothing)

    x = [dt / tau_L for dt in dt_obs_vals]

    fig = Figure(; size=(PDF_COL, round(Int, max(PDF_COL * 480 / 1400, 120))), fontsize=FONT_SIZE)

    panel_defs = [
        (1, "RMSE x₁", enkf_rmse, false),
        (2, "Posterior spread x₁", enkf_spread, false),
        (3, "z-score std", enkf_zstd, true),
    ]

    for (col, ylabel, e_y, add_ref) in panel_defs
        ax = Axis(fig[1, col];
            xlabel="Δtobs / τL",
            ylabel=ylabel,
            xscale=log10,
            xticks=(x, ["$(round(v, sigdigits=2))" for v in x]))

        e_valid = .!isnan.(e_y)

        if any(e_valid)
            lines!(ax, x[e_valid], e_y[e_valid];
                color=COLOR_ODE, linewidth=2)
            scatter!(ax, x[e_valid], e_y[e_valid];
                color=COLOR_ODE, markersize=10, marker=:circle,
                label="IEnKF")
        end

        if add_ref
            hlines!(ax, [1.0];
                color=(:black, 0.55), linewidth=1.5, linestyle=:dash,
                label="ideal (z-std = 1)")
        end

        maximum(x) >= 0.5 && vlines!(ax, [1.0];
            color=(:black, 0.25), linewidth=1, linestyle=:dot)

        axislegend(ax; position=:lt)
    end

    Label(fig[0, :];
        text="IEnKF: filter skill vs observation interval",
        fontsize=FONT_SIZE + 1, halign=:center)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

# ---------------------------------------------------------------------------
# Bifurcation, KL divergence, predictability horizon
# ---------------------------------------------------------------------------

"""
    plot_bifurcation(kappa_prime_vals, maxima_by_kappa; κ_default=0.8544, outpath=nothing) -> Figure

Bifurcation diagram: local maxima of x₁ vs κ′.
"""
function plot_bifurcation(kappa_prime_vals, maxima_by_kappa;
    κ_default=0.8544, outpath=nothing)
    fig = Figure(; size=(PDF_COL, round(Int, PDF_COL * 550 / 1200)), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1];
        xlabel="κ′  (dimensionless stiffness ratio)",
        ylabel="x₁ local maxima (log slip velocity)",
        title="Bifurcation diagram: period-doubling route to chaos")

    for (i, κp) in enumerate(kappa_prime_vals)
        mx = maxima_by_kappa[i]
        isempty(mx) && continue
        scatter!(ax, fill(κp, length(mx)), mx;
            color=(COLOR_ODE, 0.35), markersize=1.5)
    end

    vlines!(ax, [κ_default];
        color=COLOR_SDE, linewidth=1.5, linestyle=:dash,
        label="κ′ = $κ_default  (default)")
    axislegend(ax; position=:lt)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_predictability(t_vals, entropy_vals, lambda1, H_climate; outpath=nothing) -> Figure

Differential entropy H(t) vs forecast lead time, with Lyapunov growth line
and climate entropy. Intersection defines the predictability horizon.
"""
function plot_predictability(t_vals, entropy_vals, lambda1, H_climate;
    outpath=nothing)
    fig = Figure(; size=(PDF_COL, round(Int, PDF_COL * 520 / 900)), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1];
        xlabel="Forecast lead time  t",
        ylabel="Differential entropy  H(t)",
        title="Predictability horizon: entropy growth vs Lyapunov rate")

    lines!(ax, t_vals, entropy_vals;
        color=COLOR_ODE, linewidth=2.5, label="H(t)  (grid push-forward)")

    H0 = entropy_vals[1]
    t_theory = range(t_vals[1], t_vals[end]; length=300)
    lines!(ax, t_theory, H0 .+ lambda1 .* (t_theory .- t_vals[1]);
        color=(COLOR_SDE, 0.75), linewidth=1.8, linestyle=:dash,
        label="H(0) + λ₁ t  (Lyapunov growth)")

    hlines!(ax, [H_climate];
        color=(:black, 0.55), linewidth=1.5, linestyle=:dot,
        label="Attractor entropy H_∞")

    axislegend(ax; position=:rb)
    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

# ---------------------------------------------------------------------------
# Event-based forecasting
# ---------------------------------------------------------------------------

"""
    plot_event_forecast_heatmap(...) -> Figure

Three-panel figure for event-based forecast skill:
  1. P(earthquake in next 10 t.u.) vs time
  2. Posterior mean ± 1-std x₁ vs time
  3. |mean x₁ - true x₁| vs lead time with skill horizon
"""
function plot_event_forecast_heatmap(
    t_obs_all, t_forecast, event_times, future_event_times,
    p_event_assimilation, p_event_forecast,
    mean_x1_assim, std_x1_assim,
    mean_x1_forecast, std_x1_forecast,
    x1_true_assim, x1_true_forecast,
    σ_climate, T_skill_horizon;
    t_assim=nothing, t_true_hires=nothing, x1_true_hires=nothing,
    title="", outpath=nothing, max_lead_time=nothing)

    t_assim_end = isempty(t_obs_all) ? 0.0 : t_obs_all[end]
    lead_times = isempty(t_forecast) ? Float64[] : t_forecast .- t_assim_end
    title_sfx = isempty(title) ? "" : " — $title"

    # Trim forecast to useful range
    if !isnothing(max_lead_time)
        actual_max = isnan(T_skill_horizon) ? max_lead_time : max(max_lead_time, T_skill_horizon + 10.0)
        mask = lead_times .<= actual_max
        if any(mask)
            idx_trim = findlast(mask)
            t_forecast = t_forecast[1:idx_trim]
            p_event_forecast = p_event_forecast[1:idx_trim]
            mean_x1_forecast = mean_x1_forecast[1:idx_trim]
            std_x1_forecast = std_x1_forecast[1:idx_trim]
            x1_true_forecast = x1_true_forecast[1:idx_trim]
            lead_times = lead_times[1:idx_trim]
        end
    end

    fig = Figure(; size=(PDF_FULL, round(Int, PDF_FULL * 550 / 1200)), fontsize=FONT_SIZE)

    # ── Panel 2: Posterior mean ± std vs lead time ─────────────────────
    ax2 = Axis(fig[1, 1];
        xlabel="Lead time (t - t_end_obs)",
        ylabel="x₁",
        title="Posterior mean x₁ with ±1σ band")
    t_assim_plot = isnothing(t_assim) ? t_obs_all : t_assim
    t_all_x1 = vcat(t_assim_plot, t_forecast)
    lead_all_x1 = t_all_x1 .- t_assim_end
    mu_all = vcat(mean_x1_assim, mean_x1_forecast)
    sig_all = vcat(std_x1_assim, std_x1_forecast)
    if !isempty(lead_all_x1)
        band!(ax2, lead_all_x1, mu_all .- sig_all, mu_all .+ sig_all;
            color=(COLOR_ODE, 0.2))
        lines!(ax2, lead_all_x1, mu_all; color=COLOR_ODE, linewidth=2.0, label="posterior mean")
    end
    if !isnothing(x1_true_hires) && !isempty(x1_true_hires)
        lead_true = t_true_hires .- t_assim_end
        lines!(ax2, lead_true, x1_true_hires; color=COLOR_SDE, linewidth=1.0, label="true x₁")
    elseif !isempty(lead_all_x1)
        xt_all = vcat(x1_true_assim, x1_true_forecast)
        lines!(ax2, lead_all_x1, xt_all; color=COLOR_SDE, linewidth=1.5, linestyle=:dash,
            label="true x₁")
    end
    vlines!(ax2, [0.0];
        color=(:grey50, 0.7), linewidth=1.5, linestyle=:dash)
    axislegend(ax2; position=:lt)

    # ── Panel 3: Z-score vs lead time ───────────────────────────
    ax4 = Axis(fig[2, 1];
        xlabel="Lead time (t - t_end_obs)",
        ylabel="Z-score (x₁)",
        title="Forecast Error (Z-score)")
    if !isempty(lead_times)
        z_score = abs.(mean_x1_forecast .- x1_true_forecast) ./ max.(std_x1_forecast, 1e-6)
        lines!(ax4, lead_times, z_score; color=COLOR_ODE, linewidth=0.8, alpha=0.4)
        # Rolling Z-score (reduced smoothing, ~20 t.u.)
        dt_fc = length(lead_times) > 1 ? lead_times[2] - lead_times[1] : 1.0
        n_sm = max(1, round(Int, 20.0 / dt_fc))
        sm_z = [mean(z_score[max(1, i - n_sm ÷ 2):min(end, i + n_sm ÷ 2)])
                for i in eachindex(z_score)]
        lines!(ax4, lead_times, sm_z; color=COLOR_ODE, linewidth=2.0,
            label="smoothed Z-score")
        axislegend(ax4; position=:lt)
    end

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_coverage_zscore(datasets, labels, colors, lyapunov_time;
                         outpath=nothing) -> Figure

Single-panel plot showing, for each case:
  - Instantaneous chi-square score: ((x_true - μ) / σ)²  (faint line)
  - Cumulative mean chi-square score: (1/N) Σ χ²(t')     (solid line)
plus a dashed horizontal reference at χ² = 1.0 (ideal calibration: E[χ²(1)] = 1).
"""
function plot_coverage_zscore(datasets, labels, colors, lyapunov_time;
                              outpath=nothing)
    fig = Figure(; size=(PDF_COL, round(Int, PDF_COL * 630 / 1000)), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1];
        xlabel="Lead time (t.u.)",
        ylabel="Cumulative mean χ² (x₁)")

    for (ds, label, col) in zip(datasets, labels, colors)
        t_assim_end = isempty(ds.t_assim_dense) ? 0.0 : ds.t_assim_dense[end]
        lead_times = ds.t_forecast .- t_assim_end
        isempty(lead_times) && continue

        z2 = ((ds.mean_x1_forecast .- ds.x1_true_forecast) ./ max.(ds.std_x1_forecast, 1e-6)).^2
        cumz2 = cumsum(z2) ./ (1:length(z2))

        # Find first crossing of cumulative score above 1
        cross_idx = findfirst(>(1.0), cumz2)

        if isnothing(cross_idx)
            lines!(ax, lead_times, cumz2; color=col, linewidth=2.0, label=label)
        else
            lines!(ax, lead_times[1:cross_idx], cumz2[1:cross_idx]; color=col, linewidth=2.0, label=label)
            lines!(ax, lead_times[cross_idx:end], cumz2[cross_idx:end]; color=(col, 0.5), linewidth=2.0)
            vlines!(ax, [lead_times[cross_idx]]; color=(col, 0.5), linewidth=1.0, linestyle=:dash)
        end
    end

    hlines!(ax, [1.0]; color=(:black, 0.6), linewidth=1.5, linestyle=:dash,
        label="χ² = 1 (ideal)")

    ylims!(ax, 0, 5)
    axislegend(ax; position=:lt)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end
