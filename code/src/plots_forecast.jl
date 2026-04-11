# ---------------------------------------------------------------------------
# Sections 5–8: Forecasting, bifurcation, predictability, interval sensitivity
# ---------------------------------------------------------------------------

"""
    plot_interval_sensitivity(dt_obs_vals, tau_L,
                              grid_rmse, enkf_rmse,
                              grid_spread, enkf_spread,
                              grid_zstd, enkf_zstd;
                              outpath=nothing) -> Figure

Three-panel figure comparing grid filter vs EnKF as a function of Δt_obs / τ_L.
"""
function plot_interval_sensitivity(
    dt_obs_vals, tau_L::Real,
    grid_rmse, enkf_rmse,
    grid_spread, enkf_spread,
    grid_zstd, enkf_zstd;
    outpath=nothing)

    x = [dt / tau_L for dt in dt_obs_vals]   # normalised observation intervals

    fig = Figure(; size=(PDF_COL, round(Int, max(PDF_COL * 480 / 1400, 120))), fontsize=FONT_SIZE)

    panel_defs = [
        (1, "RMSE x₁", grid_rmse, enkf_rmse, false),
        (2, "Posterior spread x₁", grid_spread, enkf_spread, false),
        (3, "z-score std", grid_zstd, enkf_zstd, true),
    ]

    for (col, ylabel, g_y, e_y, add_ref) in panel_defs
        ax = Axis(fig[1, col];
            xlabel="Δtobs / τL",
            ylabel=ylabel,
            xscale=log10,
            xticks=(x, ["$(round(v, sigdigits=2))" for v in x]))

        g_valid = .!isnan.(g_y)
        e_valid = .!isnan.(e_y)

        if any(g_valid)
            lines!(ax, x[g_valid], g_y[g_valid];
                color=:royalblue, linewidth=2)
            scatter!(ax, x[g_valid], g_y[g_valid];
                color=:royalblue, markersize=10, marker=:circle,
                label="Grid Bayes")
        end

        if any(e_valid)
            lines!(ax, x[e_valid], e_y[e_valid];
                color=:crimson, linewidth=2)
            scatter!(ax, x[e_valid], e_y[e_valid];
                color=:crimson, markersize=10, marker=:utriangle,
                label="EnKF")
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
        text="Grid-based Bayes vs EnKF: filter skill vs observation interval",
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
            color=(:royalblue, 0.35), markersize=1.5)
    end

    vlines!(ax, [κ_default];
        color=:crimson, linewidth=1.5, linestyle=:dash,
        label="κ′ = $κ_default  (default)")
    axislegend(ax; position=:lt)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_kl_divergence(t_obs, kl_vals, x_true_x1; title="", outpath=nothing) -> Figure

D_KL(posterior ‖ prediction) at each analysis step.
"""
function plot_kl_divergence(t_obs, kl_vals, x_true_x1;
    title="", outpath=nothing)
    fig = Figure(; size=(PDF_COL, round(Int, max(PDF_COL * 350 / 1000, 100))), fontsize=FONT_SIZE)
    title_sfx = isempty(title) ? "" : " — $title"

    ax_kl = Axis(fig[1, 1];
        xlabel="Observation time",
        ylabel="D_KL(post ‖ prior)",
        title="Per-observation information gain$title_sfx")
    lines!(ax_kl, t_obs, kl_vals; color=(:royalblue, 0.5), linewidth=1.5)
    scatter!(ax_kl, t_obs, kl_vals; color=:royalblue, markersize=8)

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
        color=:royalblue, linewidth=2.5, label="H(t)  (grid push-forward)")

    H0 = entropy_vals[1]
    t_theory = range(t_vals[1], t_vals[end]; length=300)
    lines!(ax, t_theory, H0 .+ lambda1 .* (t_theory .- t_vals[1]);
        color=(:crimson, 0.75), linewidth=1.8, linestyle=:dash,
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

    fig = Figure(; size=(PDF_FULL, round(Int, PDF_FULL * 800 / 1200)), fontsize=FONT_SIZE)

    # ── Panel 1: P(earthquake) vs lead time ────────────────────────────
    ax1 = Axis(fig[1, 1];
        xlabel="Lead time (t - t_end_obs)",
        ylabel="P(quake, next 10 t.u.)",
        title="P(earthquake in next 10 time units)$title_sfx")
    t_all_pev = vcat(t_obs_all, t_forecast)
    pev_all = vcat(p_event_assimilation, p_event_forecast)
    lead_all = t_all_pev .- t_assim_end
    if !isempty(lead_all)
        lines!(ax1, lead_all, pev_all; color=:royalblue, linewidth=1.5)
    end
    vlines!(ax1, [0.0];
        color=(:grey50, 0.7), linewidth=1.5, linestyle=:dash, label="end of obs")
    for te in event_times
        vlines!(ax1, [te - t_assim_end]; color=(:forestgreen, 0.6), linewidth=1.0, linestyle=:dot)
    end
    for te in future_event_times
        vlines!(ax1, [te - t_assim_end]; color=(:crimson, 0.7), linewidth=1.2, linestyle=:dash)
    end
    ylims!(ax1, 0, 1)
    axislegend(ax1; position=:lt, merge=true)

    # ── Panel 2: Posterior mean ± std vs lead time ─────────────────────
    ax2 = Axis(fig[2, 1];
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
            color=(:royalblue, 0.2))
        lines!(ax2, lead_all_x1, mu_all; color=:royalblue, linewidth=2.0, label="posterior mean")
    end
    if !isnothing(x1_true_hires) && !isempty(x1_true_hires)
        lead_true = t_true_hires .- t_assim_end
        lines!(ax2, lead_true, x1_true_hires; color=:crimson, linewidth=1.0, label="true x₁")
    elseif !isempty(lead_all_x1)
        xt_all = vcat(x1_true_assim, x1_true_forecast)
        lines!(ax2, lead_all_x1, xt_all; color=:crimson, linewidth=1.5, linestyle=:dash,
            label="true x₁")
    end
    vlines!(ax2, [0.0];
        color=(:grey50, 0.7), linewidth=1.5, linestyle=:dash)
    axislegend(ax2; position=:lt)

    # ── Panel 3: Z-score vs lead time ───────────────────────────
    ax4 = Axis(fig[3, 1];
        xlabel="Lead time (t - t_end_obs)",
        ylabel="Z-score (x₁)",
        title="Forecast Error (Z-score)")
    if !isempty(lead_times)
        z_score = abs.(mean_x1_forecast .- x1_true_forecast) ./ max.(std_x1_forecast, 1e-6)
        lines!(ax4, lead_times, z_score; color=:royalblue, linewidth=0.8, alpha=0.4)
        # Rolling Z-score (reduced smoothing, ~20 t.u.)
        dt_fc = length(lead_times) > 1 ? lead_times[2] - lead_times[1] : 1.0
        n_sm = max(1, round(Int, 20.0 / dt_fc))
        sm_z = [mean(z_score[max(1, i - n_sm ÷ 2):min(end, i + n_sm ÷ 2)])
                for i in eachindex(z_score)]
        lines!(ax4, lead_times, sm_z; color=:royalblue, linewidth=2.0,
            label="smoothed Z-score")
        hlines!(ax4, [1.5];
            color=(:black, 0.6), linewidth=1.5, linestyle=:dot, label="Z = 1.5")
        if !isnan(T_skill_horizon)
            vlines!(ax4, [T_skill_horizon];
                color=(:darkorange, 0.8), linewidth=1.5, linestyle=:dash,
                label="skill horizon")
        end
        axislegend(ax4; position=:lt)
    end

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_event_forecast_comparison(ode_data, sde_data,
                                   event_times, future_event_times,
                                   σ_climate; outpath=nothing, max_lead_time=nothing) -> Figure

Side-by-side comparison (ODE truth | SDE truth) with three rows:
  Row 1: P(earthquake), Row 2: mean ± std x₁, Row 3: absolute error.
"""
function plot_event_forecast_comparison(
    ode_data, sde_data, event_times, future_event_times, σ_climate;
    outpath=nothing, max_lead_time=nothing)

    fig = Figure(; size=(round(Int, PDF_FULL * 1.25), round(Int, PDF_FULL * 1.25 * 900 / 1600)), fontsize=FONT_SIZE)

    case_labels = ["ODE truth (matched)", "SDE truth (mismatched)"]
    datasets = [ode_data, sde_data]
    col_colors = [:royalblue, :crimson]

    for (col, (label, ds, ccol)) in enumerate(zip(case_labels, datasets, col_colors))
        t_pev = hasproperty(ds, :t_assim_dense) ? ds.t_assim_dense : ds.t_obs_all
        t_assim_end = isempty(t_pev) ? 0.0 : t_pev[end]
        lead_times = isempty(ds.t_forecast) ? Float64[] : ds.t_forecast .- t_assim_end

        # Local copies for potential trimming
        t_forecast_plot = ds.t_forecast
        p_event_forecast_plot = ds.p_event_forecast
        mean_x1_forecast_plot = ds.mean_x1_forecast
        std_x1_forecast_plot = ds.std_x1_forecast
        x1_true_forecast_plot = ds.x1_true_forecast
        lead_times_plot = lead_times

        if !isnothing(max_lead_time) && !isempty(lead_times)
            actual_max = isnan(ds.T_skill_horizon) ? max_lead_time : max(max_lead_time, ds.T_skill_horizon + 10.0)
            mask = lead_times .<= actual_max
            if any(mask)
                idx_trim = findlast(mask)
                t_forecast_plot = t_forecast_plot[1:idx_trim]
                p_event_forecast_plot = p_event_forecast_plot[1:idx_trim]
                mean_x1_forecast_plot = mean_x1_forecast_plot[1:idx_trim]
                std_x1_forecast_plot = std_x1_forecast_plot[1:idx_trim]
                x1_true_forecast_plot = x1_true_forecast_plot[1:idx_trim]
                lead_times_plot = lead_times_plot[1:idx_trim]
            end
        end

        # Panel 1: P(event)
        ax1 = Axis(fig[1, col];
            xlabel="Lead time", ylabel=col == 1 ? "P(quake, next 10 t.u.)" : "",
            title="$label\nP(earthquake in next 10 t.u.)")
        t_all_pev = vcat(t_pev, t_forecast_plot)
        pev_all = vcat(ds.p_event_assimilation, p_event_forecast_plot)
        lead_all_pev = t_all_pev .- t_assim_end
        !isempty(lead_all_pev) && lines!(ax1, lead_all_pev, pev_all; color=ccol, linewidth=1.5)
        vlines!(ax1, [0.0]; color=(:grey50, 0.7), linewidth=1.5, linestyle=:dash)
        for te in event_times
            vlines!(ax1, [te - t_assim_end]; color=(:forestgreen, 0.6), linewidth=1.0, linestyle=:dot)
        end
        for te in future_event_times
            vlines!(ax1, [te - t_assim_end]; color=(:black, 0.5), linewidth=1.0, linestyle=:dot)
        end
        ylims!(ax1, 0, 1)

        # Panel 2: mean ± std
        ax2 = Axis(fig[2, col];
            xlabel="Lead time", ylabel=col == 1 ? "x₁" : "",
            title="Posterior mean ± std x₁")
        t_assim_plot = hasproperty(ds, :t_assim_dense) ? ds.t_assim_dense : ds.t_obs_all
        t_all = vcat(t_assim_plot, t_forecast_plot)
        lead_all = t_all .- t_assim_end
        mu_all = vcat(ds.mean_x1_assim, mean_x1_forecast_plot)
        sig_all = vcat(ds.std_x1_assim, std_x1_forecast_plot)
        if !isempty(lead_all)
            band!(ax2, lead_all, mu_all .- sig_all, mu_all .+ sig_all; color=(ccol, 0.2))
            lines!(ax2, lead_all, mu_all; color=ccol, linewidth=2.0, label="post. mean")
        end
        if hasproperty(ds, :t_true_hires) && !isempty(ds.t_true_hires)
            lead_true = ds.t_true_hires .- t_assim_end
            if !isnothing(max_lead_time)
                mask_tr = lead_true .<= max_lead_time
                lines!(ax2, lead_true[mask_tr], ds.x1_true_hires[mask_tr];
                    color=:black, linewidth=0.8, label="true x₁")
            else
                lines!(ax2, lead_true, ds.x1_true_hires;
                    color=:black, linewidth=0.8, label="true x₁")
            end
        elseif !isempty(lead_all)
            xt_all = vcat(ds.x1_true_assim, x1_true_forecast_plot)
            lines!(ax2, lead_all, xt_all; color=:black, linewidth=1.2,
                linestyle=:dash, label="true x₁")
        end
        vlines!(ax2, [0.0]; color=(:grey50, 0.7), linewidth=1.5, linestyle=:dash)
        col == 1 && axislegend(ax2; position=:lt)

        # Panel 3: Z-score vs lead time
        ax4 = Axis(fig[3, col];
            xlabel="Lead time", ylabel=col == 1 ? "Z-score x₁" : "",
            title="Forecast Error (Z-score)")
        if !isempty(lead_times_plot)
            z_score = abs.(mean_x1_forecast_plot .- x1_true_forecast_plot) ./ max.(std_x1_forecast_plot, 1e-6)
            lines!(ax4, lead_times_plot, z_score; color=ccol, linewidth=0.8, alpha=0.4)
            # Rolling Z-score (reduced smoothing, ~20 t.u.)
            dt_fc = length(lead_times_plot) > 1 ? lead_times_plot[2] - lead_times_plot[1] : 1.0
            n_sm = max(1, round(Int, 20.0 / dt_fc))
            sm_z = [mean(z_score[max(1, i - n_sm ÷ 2):min(end, i + n_sm ÷ 2)])
                    for i in eachindex(z_score)]
            lines!(ax4, lead_times_plot, sm_z; color=ccol, linewidth=2.0)
            hlines!(ax4, [1.5];
                color=(:black, 0.6), linewidth=1.5, linestyle=:dot, label="Z = 1.5")
            if !isnan(ds.T_skill_horizon)
                vlines!(ax4, [ds.T_skill_horizon];
                    color=:darkorange, linewidth=1.5, linestyle=:dash,
                    label="skill horizon")
            end
            col == 1 && axislegend(ax4; position=:lt)
        end
    end

    Label(fig[0, :];
        text="Event-based Bayesian forecast: ODE vs SDE truth",
        fontsize=FONT_SIZE + 2, halign=:center)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_forecast_skill_horizon(ode_T, sde_T, τ_L; outpath=nothing) -> Figure

Bar chart comparing forecast skill horizons for ODE and SDE truth cases.
"""
function plot_forecast_skill_horizon(ode_T, sde_T, τ_L; outpath=nothing)
    fig = Figure(; size=(PDF_COL, round(Int, PDF_COL * 500 / 600)), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1];
        xlabel="Case",
        ylabel="Skill horizon (time units past last observation)",
        title="Forecast skill horizon: error crosses σ_climate")

    labels = ["ODE truth\n(matched)", "SDE truth\n(mismatched)"]
    vals = [ode_T, sde_T]
    colors = [:royalblue, :crimson]

    barplot!(ax, 1:2, vals; color=colors, bar_labels=:y, label_formatter=x -> round(x, digits=1))
    ax.xticks = (1:2, labels)

    hlines!(ax, [τ_L];
        color=(:black, 0.6), linewidth=2.0, linestyle=:dash, label="Lyapunov time τ_L")

    ylims!(ax, 0, max(maximum(vals), τ_L) * 1.25)
    axislegend(ax; position=:rt)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end
