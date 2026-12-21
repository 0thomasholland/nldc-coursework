# ---------------------------------------------------------------------------
# Sections 5–8: Forecasting, bifurcation, predictability, interval sensitivity
# ---------------------------------------------------------------------------

"""
    plot_interval_sensitivity(dt_obs_vals, tau_L,
                              grid_rmse,
                              grid_spread,
                              grid_zstd;
                              outpath=nothing) -> Figure

Three-panel figure showing grid-based filter metrics as a function of Δt_obs / τ_L.
"""
function plot_interval_sensitivity(
    dt_obs_vals, tau_L::Real,
    grid_rmse,
    grid_spread,
    grid_zstd;
    outpath=nothing)

    x = [dt / tau_L for dt in dt_obs_vals]   # normalised observation intervals

    fig = Figure(; size=(PDF_COL, round(Int, max(PDF_COL * 480 / 1400, 120))), fontsize=FONT_SIZE)

    panel_defs = [
        (1, "RMSE x₁", grid_rmse, false),
        (2, "Posterior spread x₁", grid_spread, false),
        (3, "z-score std", grid_zstd, true),
    ]

    for (col, ylabel, g_y, add_ref) in panel_defs
        ax = Axis(fig[1, col];
            xlabel="Δtobs / τL",
            ylabel=ylabel,
            xscale=log10,
            xticks=(x, ["$(round(v, sigdigits=2))" for v in x]))

        g_valid = .!isnan.(g_y)

        if any(g_valid)
            lines!(ax, x[g_valid], g_y[g_valid];
                color=COLOR_ODE, linewidth=2)
            scatter!(ax, x[g_valid], g_y[g_valid];
                color=COLOR_ODE, markersize=10, marker=:circle,
                label="Grid Bayes")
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
        text="Grid-based Bayes: filter skill vs observation interval",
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
    plot_kl_divergence(t_obs, kl_vals, x_true_x1; title="", outpath=nothing) -> Figure

D_KL(posterior ‖ prediction) at each analysis step.
"""
function plot_kl_divergence(t_obs, kl_vals, x_true_x1;
    title="", outpath=nothing)
    fig = Figure(; size=(PDF_COL, round(Int, max(PDF_COL * 350 / 1000, 100))), fontsize=FONT_SIZE)
    title_sfx = isempty(title) ? "" : " — $title"

    ax_kl = Axis(fig[1, 1];
        xlabel="Observation time (t.u.)",
        ylabel="D_KL(post ‖ prior)",
        title="Per-observation information gain$title_sfx")
    lines!(ax_kl, t_obs, kl_vals; color=(COLOR_ODE, 0.5), linewidth=1.5)
    scatter!(ax_kl, t_obs, kl_vals; color=COLOR_ODE, markersize=8)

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
        xlabel="Forecast lead time  t (t.u.)",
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
    _smooth_vs_lead(v, lead, event_times) -> Vector

Rolling mean with the window that compute.jl uses for the skill horizon: a quarter of
the median inter-event time, in forecast steps, with half a window on each side. The
assimilation (lead ≤ 0) and forecast (lead > 0) parts are smoothed separately, because
their time steps differ and the skill horizon uses forecast steps only.
"""
function _smooth_vs_lead(v, lead, event_times)
    event_cycle = length(event_times) > 1 ? median(diff(event_times)) : 80.0
    n_smooth = max(1, round(Int, (event_cycle / 4.0) / DT_FORECAST_SUB))
    out = similar(v)
    for idx in (findall(<=(0), lead), findall(>(0), lead))
        isempty(idx) && continue
        is_forecast = lead[idx[1]] > 0
        n = is_forecast || length(idx) < 2 ? n_smooth :
            max(1, round(Int, n_smooth * DT_FORECAST_SUB / (lead[idx[2]] - lead[idx[1]])))
        seg = v[idx]
        out[idx] = [mean(seg[max(1, i - n ÷ 2):min(end, i + n ÷ 2)]) for i in eachindex(seg)]
    end
    return out
end

# Labelled plots of several axes and their labels, for one shared legend.
function _labelled(axes...)
    entries = [Makie.get_labeled_plots(ax; merge=false, unique=false) for ax in axes]
    return reduce(vcat, first.(entries)), reduce(vcat, last.(entries))
end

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
        xlabel="Lead time, t − t_end_obs (t.u.)",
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

    # ── Panel 3: Z-score vs lead time ───────────────────────────
    ax4 = Axis(fig[2, 1];
        xlabel="Lead time, t − t_end_obs (t.u.)",
        ylabel="Z-score (x₁)",
        title="Forecast Error (Z-score)")
    if !isempty(lead_times)
        z_score = abs.(mean_x1_forecast .- x1_true_forecast) ./ max.(std_x1_forecast, 1e-6)
        lines!(ax4, lead_times, z_score; color=COLOR_ODE, linewidth=0.8, alpha=0.4)
        sm_z = _smooth_vs_lead(z_score, lead_times, event_times)
        lines!(ax4, lead_times, sm_z; color=COLOR_ODE, linewidth=2.0,
            label="smoothed Z-score")
    end
    hlines!(ax4, [1.5]; color=(:black, 0.6), linewidth=1.5, linestyle=:dash, label="skill threshold")
    ylims!(ax4, 0, 5)

    Legend(fig[3, 1], ax4; orientation=:horizontal, framevisible=true,
           tellwidth=false, tellheight=true)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_event_forecast_comparison(ode_data, sde_data, event_times, future_event_times,
                                   σ_climate; sde_x23_data=nothing,
                                   outpath=nothing, max_lead_time=nothing,
                                   min_lead_time=nothing) -> Figure

Side-by-side comparison (ODE truth | SDE truth(s)) with two columns:
  Col 1: mean ± std x₁, Col 2: Z-score forecast error.
"""
function plot_event_forecast_comparison(
    ode_data, sde_data, event_times, future_event_times, σ_climate;
    sde_x23_data=nothing, outpath=nothing, max_lead_time=nothing,
    min_lead_time=nothing)

    case_labels = ["ODE truth (matched)", "SDE(x₁) truth"]
    datasets = [ode_data, sde_data]
    col_colors = [COLOR_ODE, COLOR_SDE]
    if !isnothing(sde_x23_data)
        push!(case_labels, "SDE(x₂x₃) truth")
        push!(datasets, sde_x23_data)
        push!(col_colors, COLOR_SDE_X23)
    end
    n_cases = length(datasets)

    fig = Figure(; size=(round(Int, PDF_FULL * 1.1), round(Int, PDF_FULL * 0.42 * n_cases)), fontsize=FONT_SIZE)

    ax1_ref = ax2_ref = nothing
    for (row, (label, ds, ccol)) in enumerate(zip(case_labels, datasets, col_colors))
        t_pev = hasproperty(ds, :t_assim_dense) ? ds.t_assim_dense : ds.t_obs_all
        t_assim_end = isempty(t_pev) ? 0.0 : t_pev[end]
        lead_times = isempty(ds.t_forecast) ? Float64[] : ds.t_forecast .- t_assim_end

        # Local copies for potential trimming
        t_forecast_plot = ds.t_forecast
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
                mean_x1_forecast_plot = mean_x1_forecast_plot[1:idx_trim]
                std_x1_forecast_plot = std_x1_forecast_plot[1:idx_trim]
                x1_true_forecast_plot = x1_true_forecast_plot[1:idx_trim]
                lead_times_plot = lead_times_plot[1:idx_trim]
            end
        end

        x_lo = isnothing(min_lead_time) ? -200.0 : min_lead_time

        # Column 1: mean ± std
        ax1 = Axis(fig[row, 1];
            xlabel="Lead time (t.u.)", ylabel="x₁",
            title="$label — Posterior mean ± std x₁",
            xautolimitmargin=(0, 0))
        t_assim_plot = hasproperty(ds, :t_assim_dense) ? ds.t_assim_dense : ds.t_obs_all
        t_all = vcat(t_assim_plot, t_forecast_plot)
        lead_all = t_all .- t_assim_end
        mu_all = vcat(ds.mean_x1_assim, mean_x1_forecast_plot)
        sig_all = vcat(ds.std_x1_assim, std_x1_forecast_plot)
        xt_all = vcat(ds.x1_true_assim, x1_true_forecast_plot)

        mask_all = lead_all .>= x_lo
        !isnothing(max_lead_time) && (mask_all .&= lead_all .<= max_lead_time)
        lead_all = lead_all[mask_all]
        mu_all   = mu_all[mask_all]
        sig_all  = sig_all[mask_all]
        xt_all   = xt_all[mask_all]

        vspan!(ax1, x_lo, 0.0; color=(:grey80, 0.35))
        if !isempty(lead_all)
            band!(ax1, lead_all, mu_all .- sig_all, mu_all .+ sig_all; color=(ccol, 0.2))
            lines!(ax1, lead_all, mu_all; color=ccol, linewidth=2.0, label="post. mean")
        end
        if hasproperty(ds, :t_true_hires) && !isempty(ds.t_true_hires)
            lead_true = ds.t_true_hires .- t_assim_end
            mask_tr = lead_true .>= x_lo
            !isnothing(max_lead_time) && (mask_tr .&= lead_true .<= max_lead_time)
            lines!(ax1, lead_true[mask_tr], ds.x1_true_hires[mask_tr];
                color=:black, linewidth=0.8, label="true x₁")
        elseif !isempty(lead_all)
            lines!(ax1, lead_all, xt_all; color=:black, linewidth=1.2,
                linestyle=:dash, label="true x₁")
        end
        # Noisy observations (assimilation window)
        if hasproperty(ds, :y_obs_all) && !isempty(ds.t_obs_all) &&
                hasproperty(ds, :t_assim_dense) && !isempty(ds.t_assim_dense)
            obs_leads = ds.t_obs_all .- t_assim_end
            obs_mask = obs_leads .<= 0.0 .&& obs_leads .>= x_lo
            if any(obs_mask)
                obs_x1 = ds.y_obs_all[obs_mask]
                scatter!(ax1, obs_leads[obs_mask], obs_x1;
                    color=COLOR_OBS, markersize=8, label="obs")
            end
        end
        vlines!(ax1, [0.0]; color=(:grey50, 0.7), linewidth=1.5, linestyle=:dash, label="last obs")

        ev_leads1 = vcat(event_times, future_event_times) .- t_assim_end
        filter!(t -> t >= x_lo, ev_leads1)
        !isnothing(max_lead_time) && filter!(t -> t <= max_lead_time, ev_leads1)
        isempty(ev_leads1) || vlines!(ax1, ev_leads1; color=(:black, 0.15), linewidth=0.8)

        row == 1 && (ax1_ref = ax1)

        # Column 2: Z-score vs lead time
        ax2 = Axis(fig[row, 2];
            xlabel="Lead time (t.u.)", ylabel="Z-score x₁",
            title="$label — Forecast Error (Z-score)",
            xautolimitmargin=(0, 0))
        vspan!(ax2, x_lo, 0.0; color=(:grey80, 0.35))

        if !isempty(lead_all)
            z_all = abs.(mu_all .- xt_all) ./ max.(sig_all, 1e-6)

            lines!(ax2, lead_all, z_all; color=(ccol, 0.2), linewidth=0.8)

            sm_z = _smooth_vs_lead(z_all, lead_all, event_times)
            lines!(ax2, lead_all, sm_z; color=ccol, linewidth=2.0)
        end

        ev_leads2 = vcat(event_times, future_event_times) .- t_assim_end
        filter!(t -> t >= x_lo, ev_leads2)
        !isnothing(max_lead_time) && filter!(t -> t <= max_lead_time, ev_leads2)
        isempty(ev_leads2) || vlines!(ax2, ev_leads2; color=(:black, 0.15), linewidth=0.8,
            label="events (ODE)")

        hlines!(ax2, [1.5]; color=(:black, 0.6), linewidth=1.5, linestyle=:dash,
                label="z = 1.5")
        ylims!(ax2, 0, 5)
        row == 1 && (ax2_ref = ax2)
        linkxaxes!(ax1, ax2)
        x_hi = isempty(lead_times_plot) ? (isnothing(max_lead_time) ? 0.0 : Float64(max_lead_time)) : maximum(lead_times_plot)
        xlims!(ax1, x_lo, x_hi)
    end

    Legend(fig[n_cases+1, :], _labelled(ax1_ref, ax2_ref)...; orientation=:horizontal, framevisible=true,
           tellwidth=false, tellheight=true)
    Label(fig[0, :];
        text="Event-based Bayesian forecast: ODE vs SDE truth",
        fontsize=FONT_SIZE + 2, halign=:center)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_event_forecast_rmse_comparison(ode_data, sde_data, event_times, future_event_times,
                                        σ_climate; sde_x23_data=nothing,
                                        outpath=nothing, max_lead_time=nothing,
                                        min_lead_time=nothing) -> Figure

Side-by-side comparison (ODE truth | SDE truth(s)) with two columns:
  Col 1: mean ± std x₁, Col 2: absolute error (RMSE).
"""
function plot_event_forecast_rmse_comparison(
    ode_data, sde_data, event_times, future_event_times, σ_climate;
    sde_x23_data=nothing, outpath=nothing, max_lead_time=nothing,
    min_lead_time=nothing)

    case_labels = ["ODE truth (matched)", "SDE(x₁) truth"]
    datasets = [ode_data, sde_data]
    col_colors = [COLOR_ODE, COLOR_SDE]
    if !isnothing(sde_x23_data)
        push!(case_labels, "SDE(x₂x₃) truth")
        push!(datasets, sde_x23_data)
        push!(col_colors, COLOR_SDE_X23)
    end
    n_cases = length(datasets)

    fig = Figure(; size=(round(Int, PDF_FULL * 1.1), round(Int, PDF_FULL * 0.42 * n_cases)), fontsize=FONT_SIZE)

    ax1_ref = ax2_ref = nothing
    for (row, (label, ds, ccol)) in enumerate(zip(case_labels, datasets, col_colors))
        t_pev = hasproperty(ds, :t_assim_dense) ? ds.t_assim_dense : ds.t_obs_all
        t_assim_end = isempty(t_pev) ? 0.0 : t_pev[end]
        lead_times = isempty(ds.t_forecast) ? Float64[] : ds.t_forecast .- t_assim_end

        # Local copies for potential trimming
        t_forecast_plot = ds.t_forecast
        mean_x1_forecast_plot = ds.mean_x1_forecast
        std_x1_forecast_plot = ds.std_x1_forecast
        x1_true_forecast_plot = ds.x1_true_forecast
        lead_times_plot = lead_times
        marg_x1_forecast_plot = hasproperty(ds, :marg_x1_forecast) ? ds.marg_x1_forecast : Vector{Float64}[]

        if !isnothing(max_lead_time) && !isempty(lead_times)
            actual_max = isnan(ds.T_skill_horizon) ? max_lead_time : max(max_lead_time, ds.T_skill_horizon + 10.0)
            mask = lead_times .<= actual_max
            if any(mask)
                idx_trim = findlast(mask)
                t_forecast_plot = t_forecast_plot[1:idx_trim]
                mean_x1_forecast_plot = mean_x1_forecast_plot[1:idx_trim]
                std_x1_forecast_plot = std_x1_forecast_plot[1:idx_trim]
                x1_true_forecast_plot = x1_true_forecast_plot[1:idx_trim]
                lead_times_plot = lead_times_plot[1:idx_trim]
                !isempty(marg_x1_forecast_plot) && (marg_x1_forecast_plot = marg_x1_forecast_plot[1:idx_trim])
            end
        end

        # Column 1: mean ± std
        ax1 = Axis(fig[row, 1];
            xlabel="Lead time (t.u.)", ylabel="x₁",
            title="$label — Posterior mean ± std x₁",
            xautolimitmargin=(0, 0))
        t_assim_plot = hasproperty(ds, :t_assim_dense) ? ds.t_assim_dense : ds.t_obs_all
        t_all = vcat(t_assim_plot, t_forecast_plot)
        lead_all = t_all .- t_assim_end
        mu_all = vcat(ds.mean_x1_assim, mean_x1_forecast_plot)
        sig_all = vcat(ds.std_x1_assim, std_x1_forecast_plot)
        xt_all = vcat(ds.x1_true_assim, x1_true_forecast_plot)

        if !isnothing(min_lead_time)
            mask_all = lead_all .>= min_lead_time
            lead_all = lead_all[mask_all]
            mu_all = mu_all[mask_all]
            sig_all = sig_all[mask_all]
            xt_all = xt_all[mask_all]
        end
        # Grey out assimilation region (negative lead time)
        x_lo = isnothing(min_lead_time) ? -200.0 : min_lead_time
        vspan!(ax1, x_lo, 0.0; color=(:grey80, 0.35))

        if !isempty(lead_all)
            band!(ax1, lead_all, mu_all .- sig_all, mu_all .+ sig_all; color=(ccol, 0.2))
            lines!(ax1, lead_all, mu_all; color=ccol, linewidth=2.0, label="post. mean")
        end
        if hasproperty(ds, :t_true_hires) && !isempty(ds.t_true_hires)
            lead_true = ds.t_true_hires .- t_assim_end
            mask_tr = trues(length(lead_true))
            !isnothing(max_lead_time) && (mask_tr .&= lead_true .<= max_lead_time)
            !isnothing(min_lead_time) && (mask_tr .&= lead_true .>= min_lead_time)
            lines!(ax1, lead_true[mask_tr], ds.x1_true_hires[mask_tr];
                color=:black, linewidth=0.8, label="true x₁")
        elseif !isempty(lead_all)
            lines!(ax1, lead_all, xt_all; color=:black, linewidth=1.2,
                linestyle=:dash, label="true x₁")
        end
        # Noisy observations (assimilation window)
        if hasproperty(ds, :y_obs_all) && !isempty(ds.t_obs_all) &&
                hasproperty(ds, :t_assim_dense) && !isempty(ds.t_assim_dense)
            obs_leads = ds.t_obs_all .- t_assim_end
            obs_mask = obs_leads .<= 0.0
            !isnothing(min_lead_time) && (obs_mask .&= obs_leads .>= min_lead_time)
            if any(obs_mask)
                obs_x1 = ds.y_obs_all[obs_mask]
                scatter!(ax1, obs_leads[obs_mask], obs_x1;
                    color=COLOR_OBS, markersize=8, label="obs")
            end
        end
        vlines!(ax1, [0.0]; color=(:grey50, 0.7), linewidth=1.5, linestyle=:dash, label="last obs")

        # True x₁ event lines on ax1
        ev_leads1 = vcat(event_times, future_event_times) .- t_assim_end
        !isnothing(min_lead_time) && filter!(t -> t >= min_lead_time, ev_leads1)
        !isnothing(max_lead_time) && filter!(t -> t <= max_lead_time, ev_leads1)
        isempty(ev_leads1) || vlines!(ax1, ev_leads1; color=(:black, 0.15), linewidth=0.8)

        row == 1 && (ax1_ref = ax1)

        # Column 2: Absolute error vs lead time
        ax2 = Axis(fig[row, 2];
            xlabel="Lead time (t.u.)", ylabel="|mean x₁ − true x₁|",
            title="$label — Absolute Error",
            xautolimitmargin=(0, 0))
        row == 1 && (ax2_ref = ax2)
        vspan!(ax2, x_lo, 0.0; color=(:grey80, 0.35))

        if !isempty(lead_all)
            err_all = abs.(mu_all .- xt_all)

            # Raw error (transparent)
            lines!(ax2, lead_all, err_all;
                   color=(ccol, 0.2), linewidth=0.8)

            # Rolling smoothed error
            sm_err = _smooth_vs_lead(err_all, lead_all, event_times)
            lines!(ax2, lead_all, sm_err; color=ccol, linewidth=2.0)
        end

        # True x₁ event lines on ax2
        ev_leads2 = vcat(event_times, future_event_times) .- t_assim_end
        !isnothing(min_lead_time) && filter!(t -> t >= min_lead_time, ev_leads2)
        !isnothing(max_lead_time) && filter!(t -> t <= max_lead_time, ev_leads2)
        isempty(ev_leads2) || vlines!(ax2, ev_leads2; color=(:black, 0.15), linewidth=0.8,
            label="events (ODE)")
    end

    Legend(fig[n_cases+1, :], _labelled(ax1_ref, ax2_ref)...; orientation=:horizontal, framevisible=true,
           tellwidth=false, tellheight=true)
    Label(fig[0, :];
        text="Event-based Bayesian forecast: ODE vs SDE truth (RMSE)",
        fontsize=FONT_SIZE + 2, halign=:center)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_event_forecast_pdf_comparison(ode_data, sde_data, event_times, future_event_times,
                                       σ_climate; sde_x23_data=nothing,
                                       outpath=nothing, max_lead_time=nothing,
                                       min_lead_time=nothing) -> Figure

Same layout as plot_event_forecast_rmse_comparison but col 1 shows the full marginal PDF
as a heatmap (from marg_x1_forecast) instead of mean ± std lines.
"""
function plot_event_forecast_pdf_comparison(
    ode_data, sde_data, event_times, future_event_times, σ_climate;
    sde_x23_data=nothing, outpath=nothing, max_lead_time=nothing,
    min_lead_time=nothing, clip_quantile=0.97)

    case_labels = ["ODE truth (matched)", "SDE(x₁) truth"]
    datasets = [ode_data, sde_data]
    col_colors = [COLOR_ODE, COLOR_SDE]
    if !isnothing(sde_x23_data)
        push!(case_labels, "SDE(x₂x₃) truth")
        push!(datasets, sde_x23_data)
        push!(col_colors, COLOR_SDE_X23)
    end
    n_cases = length(datasets)

    fig = Figure(; size=(round(Int, PDF_FULL * 1.1), round(Int, PDF_FULL * 0.42 * n_cases)), fontsize=FONT_SIZE)

    ax1_ref = ax2_ref = nothing
    for (row, (label, ds, ccol)) in enumerate(zip(case_labels, datasets, col_colors))
        t_pev = hasproperty(ds, :t_assim_dense) ? ds.t_assim_dense : ds.t_obs_all
        t_assim_end = isempty(t_pev) ? 0.0 : t_pev[end]
        lead_times = isempty(ds.t_forecast) ? Float64[] : ds.t_forecast .- t_assim_end

        t_forecast_plot   = ds.t_forecast
        x1_true_forecast_plot = ds.x1_true_forecast
        mean_x1_forecast_plot = ds.mean_x1_forecast
        std_x1_forecast_plot  = ds.std_x1_forecast
        lead_times_plot   = lead_times
        marg_x1_plot      = hasproperty(ds, :marg_x1_forecast) ? ds.marg_x1_forecast : Vector{Float64}[]

        if !isnothing(max_lead_time) && !isempty(lead_times)
            actual_max = isnan(ds.T_skill_horizon) ? max_lead_time : max(max_lead_time, ds.T_skill_horizon + 10.0)
            mask = lead_times .<= actual_max
            if any(mask)
                idx_trim = findlast(mask)
                t_forecast_plot       = t_forecast_plot[1:idx_trim]
                x1_true_forecast_plot = x1_true_forecast_plot[1:idx_trim]
                mean_x1_forecast_plot = mean_x1_forecast_plot[1:idx_trim]
                std_x1_forecast_plot  = std_x1_forecast_plot[1:idx_trim]
                lead_times_plot       = lead_times_plot[1:idx_trim]
                !isempty(marg_x1_plot) && (marg_x1_plot = marg_x1_plot[1:idx_trim])
            end
        end

        x_lo = isnothing(min_lead_time) ? -200.0 : min_lead_time

        # ── Col 1: heatmap of marginal PDF ──────────────────────────────────
        ax1 = Axis(fig[row, 1];
            xlabel="Lead time (t.u.)", ylabel="x₁",
            title="$label — Forecast PDF p(x₁|y₁…yₜ)",
            xautolimitmargin=(0, 0))
        # Filter posterior heatmap for assimilation window (negative lead times)
        am_leads = Float64[]
        if hasproperty(ds, :marg_x1_assim) && !isempty(ds.marg_x1_assim) &&
                hasproperty(ds, :t_marg_assim) && hasproperty(ds, :x1n_nodes)
            am_leads = ds.t_marg_assim .- t_assim_end
            if !isempty(am_leads)
                am_mat = Matrix(hcat(ds.marg_x1_assim...)')
                clim_hi_am = quantile(vec(am_mat), clip_quantile)
                heatmap!(ax1, am_leads, ds.x1n_nodes, am_mat;
                    colormap=COLORMAP_ASSIM, colorrange=(0.0, clim_hi_am), interpolate=true)
            end
        end
        vspan_lo = isempty(am_leads) ? x_lo : max(x_lo, minimum(am_leads))
        vspan!(ax1, vspan_lo, 0.0; color=(:grey80, 0.35))

        # Forecast PDF heatmap (positive lead times)
        if !isempty(marg_x1_plot) && hasproperty(ds, :x1f_nodes) && !isempty(lead_times_plot)
            marg_mat = Matrix(hcat(marg_x1_plot...)')   # (n_t × n_x1)
            clim_hi = quantile(vec(marg_mat), clip_quantile)
            heatmap!(ax1, lead_times_plot, ds.x1f_nodes, marg_mat;
                colormap=COLORMAP_ASSIM, colorrange=(0.0, clim_hi))
        end

        # True trajectory overlay
        if hasproperty(ds, :t_true_hires) && !isempty(ds.t_true_hires)
            lead_true = ds.t_true_hires .- t_assim_end
            mask_tr = trues(length(lead_true))
            !isnothing(max_lead_time) && (mask_tr .&= lead_true .<= max_lead_time)
            !isnothing(min_lead_time) && (mask_tr .&= lead_true .>= min_lead_time)
            lines!(ax1, lead_true[mask_tr], ds.x1_true_hires[mask_tr];
                color=:black, linewidth=0.8, label="true x₁")
        elseif !isempty(lead_times_plot)
            if hasproperty(ds, :t_assim_dense) && !isempty(ds.t_assim_dense)
                assim_leads = ds.t_assim_dense .- t_assim_end
                lines!(ax1, assim_leads, ds.x1_true_assim;
                    color=:black, linewidth=1.0, linestyle=:dash)
            end
            lines!(ax1, lead_times_plot, x1_true_forecast_plot;
                color=:black, linewidth=1.0, linestyle=:dash, label="true x₁")
        end
        # Noisy observations (assimilation window)
        if hasproperty(ds, :y_obs_all) && !isempty(ds.t_obs_all) &&
                hasproperty(ds, :t_assim_dense) && !isempty(ds.t_assim_dense)
            obs_leads = ds.t_obs_all .- t_assim_end
            obs_mask = obs_leads .<= 0.0
            !isnothing(min_lead_time) && (obs_mask .&= obs_leads .>= min_lead_time)
            if any(obs_mask)
                obs_x1 = ds.y_obs_all[obs_mask]
                scatter!(ax1, obs_leads[obs_mask], obs_x1;
                    color=COLOR_OBS, markersize=8, label="obs")
            end
        end
        vlines!(ax1, [0.0]; color=(:grey50, 0.7), linewidth=1.5, linestyle=:dash, label="last obs")

        ev_leads1 = vcat(event_times, future_event_times) .- t_assim_end
        !isnothing(min_lead_time) && filter!(t -> t >= min_lead_time, ev_leads1)
        !isnothing(max_lead_time) && filter!(t -> t <= max_lead_time, ev_leads1)
        isempty(ev_leads1) || vlines!(ax1, ev_leads1; color=(:white, 0.3), linewidth=0.8)
        row == 1 && (ax1_ref = ax1)

        # ── Col 2: absolute error (same as rmse_comparison) ─────────────────
        ax2 = Axis(fig[row, 2];
            xlabel="Lead time (t.u.)", ylabel="|mean x₁ − true x₁|",
            title="$label — Absolute Error",
            xautolimitmargin=(0, 0))
        row == 1 && (ax2_ref = ax2)
        vspan!(ax2, x_lo, 0.0; color=(:grey80, 0.35))

        t_assim_plot = hasproperty(ds, :t_assim_dense) ? ds.t_assim_dense : ds.t_obs_all
        t_all   = vcat(t_assim_plot, t_forecast_plot)
        lead_all = t_all .- t_assim_end
        mu_all  = vcat(ds.mean_x1_assim, mean_x1_forecast_plot)
        xt_all  = vcat(ds.x1_true_assim, x1_true_forecast_plot)
        mask_all = lead_all .>= x_lo
        !isnothing(max_lead_time) && (mask_all .&= lead_all .<= max_lead_time)
        lead_all = lead_all[mask_all]
        mu_all   = mu_all[mask_all]
        xt_all   = xt_all[mask_all]

        if !isempty(lead_all)
            err_all = abs.(mu_all .- xt_all)
            lines!(ax2, lead_all, err_all; color=(ccol, 0.2), linewidth=0.8)
            sm_err = _smooth_vs_lead(err_all, lead_all, event_times)
            lines!(ax2, lead_all, sm_err; color=ccol, linewidth=2.0)
        end

        ev_leads2 = vcat(event_times, future_event_times) .- t_assim_end
        filter!(t -> t >= x_lo, ev_leads2)
        !isnothing(max_lead_time) && filter!(t -> t <= max_lead_time, ev_leads2)
        isempty(ev_leads2) || vlines!(ax2, ev_leads2; color=(:black, 0.15), linewidth=0.8,
            label="events (ODE)")

        linkxaxes!(ax1, ax2)
        x_hi = isempty(lead_times_plot) ? (isnothing(max_lead_time) ? 0.0 : Float64(max_lead_time)) : maximum(lead_times_plot)
        xlims!(ax1, vspan_lo, x_hi)
    end

    Legend(fig[n_cases+1, 1], _labelled(ax1_ref, ax2_ref)...; orientation=:horizontal, nbanks=2, framevisible=true,
           tellwidth=false, tellheight=true)
    # Each heat map has two colour scales, one either side of lead time 0
    Colorbar(fig[n_cases+1, 2]; colormap=COLORMAP_ASSIM, limits=(0, 1), vertical=false,
        highclip=Makie.to_colormap(COLORMAP_ASSIM)[end], height=8, flipaxis=false,
        label="density / its $(round(Int, 100clip_quantile))th percentile")
    Label(fig[0, :];
        text="Event-based Bayesian forecast: ODE vs SDE truth (PDF)",
        fontsize=FONT_SIZE + 2, halign=:center)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_event_forecast_pdf_zscore_comparison(ode_data, sde_data, event_times, future_event_times,
                                              σ_climate; sde_x23_data=nothing,
                                              outpath=nothing, max_lead_time=nothing,
                                              min_lead_time=nothing, clip_quantile=0.97) -> Figure

Same layout as plot_event_forecast_pdf_comparison but col 2 shows Z-score instead of absolute error.
  Col 1: full marginal PDF heatmap, Col 2: Z-score forecast error.
"""
function plot_event_forecast_pdf_zscore_comparison(
    ode_data, sde_data, event_times, future_event_times, σ_climate;
    sde_x23_data=nothing, outpath=nothing, max_lead_time=nothing,
    min_lead_time=nothing, clip_quantile=0.97)

    case_labels = ["ODE truth (matched)", "SDE(x₁) truth"]
    datasets = [ode_data, sde_data]
    col_colors = [COLOR_ODE, COLOR_SDE]
    if !isnothing(sde_x23_data)
        push!(case_labels, "SDE(x₂x₃) truth")
        push!(datasets, sde_x23_data)
        push!(col_colors, COLOR_SDE_X23)
    end
    n_cases = length(datasets)

    fig = Figure(; size=(round(Int, PDF_FULL * 1.1), round(Int, PDF_FULL * 0.42 * n_cases)), fontsize=FONT_SIZE)

    ax1_ref = ax2_ref = nothing
    for (row, (label, ds, ccol)) in enumerate(zip(case_labels, datasets, col_colors))
        t_pev = hasproperty(ds, :t_assim_dense) ? ds.t_assim_dense : ds.t_obs_all
        t_assim_end = isempty(t_pev) ? 0.0 : t_pev[end]
        lead_times = isempty(ds.t_forecast) ? Float64[] : ds.t_forecast .- t_assim_end

        t_forecast_plot       = ds.t_forecast
        x1_true_forecast_plot = ds.x1_true_forecast
        mean_x1_forecast_plot = ds.mean_x1_forecast
        std_x1_forecast_plot  = ds.std_x1_forecast
        lead_times_plot       = lead_times
        marg_x1_plot          = hasproperty(ds, :marg_x1_forecast) ? ds.marg_x1_forecast : Vector{Float64}[]

        if !isnothing(max_lead_time) && !isempty(lead_times)
            actual_max = isnan(ds.T_skill_horizon) ? max_lead_time : max(max_lead_time, ds.T_skill_horizon + 10.0)
            mask = lead_times .<= actual_max
            if any(mask)
                idx_trim = findlast(mask)
                t_forecast_plot       = t_forecast_plot[1:idx_trim]
                x1_true_forecast_plot = x1_true_forecast_plot[1:idx_trim]
                mean_x1_forecast_plot = mean_x1_forecast_plot[1:idx_trim]
                std_x1_forecast_plot  = std_x1_forecast_plot[1:idx_trim]
                lead_times_plot       = lead_times_plot[1:idx_trim]
                !isempty(marg_x1_plot) && (marg_x1_plot = marg_x1_plot[1:idx_trim])
            end
        end

        x_lo = isnothing(min_lead_time) ? -200.0 : min_lead_time

        # ── Col 1: heatmap of marginal PDF (identical to pdf_comparison) ────
        ax1 = Axis(fig[row, 1];
            xlabel="Lead time (t.u.)", ylabel="x₁",
            title="$label — Forecast PDF p(x₁|y₁…yₜ)",
            xautolimitmargin=(0, 0))
        am_leads = Float64[]
        if hasproperty(ds, :marg_x1_assim) && !isempty(ds.marg_x1_assim) &&
                hasproperty(ds, :t_marg_assim) && hasproperty(ds, :x1n_nodes)
            am_leads = ds.t_marg_assim .- t_assim_end
            if !isempty(am_leads)
                am_mat = Matrix(hcat(ds.marg_x1_assim...)')
                clim_hi_am = quantile(vec(am_mat), clip_quantile)
                heatmap!(ax1, am_leads, ds.x1n_nodes, am_mat;
                    colormap=COLORMAP_ASSIM, colorrange=(0.0, clim_hi_am), interpolate=true)
            end
        end
        vspan_lo = isempty(am_leads) ? x_lo : max(x_lo, minimum(am_leads))
        vspan!(ax1, vspan_lo, 0.0; color=(:grey80, 0.35))

        if !isempty(marg_x1_plot) && hasproperty(ds, :x1f_nodes) && !isempty(lead_times_plot)
            marg_mat = Matrix(hcat(marg_x1_plot...)')
            clim_hi = quantile(vec(marg_mat), clip_quantile)
            heatmap!(ax1, lead_times_plot, ds.x1f_nodes, marg_mat;
                colormap=COLORMAP_ASSIM, colorrange=(0.0, clim_hi))
        end

        if hasproperty(ds, :t_true_hires) && !isempty(ds.t_true_hires)
            lead_true = ds.t_true_hires .- t_assim_end
            mask_tr = lead_true .>= x_lo
            !isnothing(max_lead_time) && (mask_tr .&= lead_true .<= max_lead_time)
            lines!(ax1, lead_true[mask_tr], ds.x1_true_hires[mask_tr];
                color=:black, linewidth=0.8, label="true x₁")
        elseif !isempty(lead_times_plot)
            if hasproperty(ds, :t_assim_dense) && !isempty(ds.t_assim_dense)
                assim_leads = ds.t_assim_dense .- t_assim_end
                lines!(ax1, assim_leads, ds.x1_true_assim;
                    color=:black, linewidth=1.0, linestyle=:dash)
            end
            lines!(ax1, lead_times_plot, x1_true_forecast_plot;
                color=:black, linewidth=1.0, linestyle=:dash, label="true x₁")
        end
        if hasproperty(ds, :y_obs_all) && !isempty(ds.t_obs_all) &&
                hasproperty(ds, :t_assim_dense) && !isempty(ds.t_assim_dense)
            obs_leads = ds.t_obs_all .- t_assim_end
            obs_mask = obs_leads .<= 0.0 .&& obs_leads .>= x_lo
            if any(obs_mask)
                obs_x1 = ds.y_obs_all[obs_mask]
                scatter!(ax1, obs_leads[obs_mask], obs_x1;
                    color=COLOR_OBS, markersize=8, label="obs")
            end
        end
        vlines!(ax1, [0.0]; color=(:grey50, 0.7), linewidth=1.5, linestyle=:dash, label="last obs")

        ev_leads1 = vcat(event_times, future_event_times) .- t_assim_end
        filter!(t -> t >= x_lo, ev_leads1)
        !isnothing(max_lead_time) && filter!(t -> t <= max_lead_time, ev_leads1)
        isempty(ev_leads1) || vlines!(ax1, ev_leads1; color=(:white, 0.3), linewidth=0.8)
        row == 1 && (ax1_ref = ax1)

        # ── Col 2: Z-score ───────────────────────────────────────────────────
        ax2 = Axis(fig[row, 2];
            xlabel="Lead time (t.u.)", ylabel="Z-score x₁",
            title="$label — Forecast Error (Z-score)",
            xautolimitmargin=(0, 0))
        vspan!(ax2, x_lo, 0.0; color=(:grey80, 0.35))

        t_assim_plot = hasproperty(ds, :t_assim_dense) ? ds.t_assim_dense : ds.t_obs_all
        t_all    = vcat(t_assim_plot, t_forecast_plot)
        lead_all = t_all .- t_assim_end
        mu_all   = vcat(ds.mean_x1_assim, mean_x1_forecast_plot)
        sig_all  = vcat(ds.std_x1_assim, std_x1_forecast_plot)
        xt_all   = vcat(ds.x1_true_assim, x1_true_forecast_plot)
        mask_all = lead_all .>= x_lo
        !isnothing(max_lead_time) && (mask_all .&= lead_all .<= max_lead_time)
        lead_all = lead_all[mask_all]
        mu_all   = mu_all[mask_all]
        sig_all  = sig_all[mask_all]
        xt_all   = xt_all[mask_all]

        if !isempty(lead_all)
            z_all = abs.(mu_all .- xt_all) ./ max.(sig_all, 1e-6)
            lines!(ax2, lead_all, z_all; color=(ccol, 0.2), linewidth=0.8)
            sm_z = _smooth_vs_lead(z_all, lead_all, event_times)
            lines!(ax2, lead_all, sm_z; color=ccol, linewidth=2.0)
        end

        ev_leads2 = vcat(event_times, future_event_times) .- t_assim_end
        filter!(t -> t >= x_lo, ev_leads2)
        !isnothing(max_lead_time) && filter!(t -> t <= max_lead_time, ev_leads2)
        isempty(ev_leads2) || vlines!(ax2, ev_leads2; color=(:black, 0.15), linewidth=0.8,
            label="events (ODE)")

        hlines!(ax2, [1.5]; color=(:black, 0.6), linewidth=1.5, linestyle=:dash,
                label="z = 1.5")
        ylims!(ax2, 0, 5)
        row == 1 && (ax2_ref = ax2)
        linkxaxes!(ax1, ax2)
        x_hi = isempty(lead_times_plot) ? (isnothing(max_lead_time) ? 0.0 : Float64(max_lead_time)) : maximum(lead_times_plot)
        xlims!(ax1, vspan_lo, x_hi)
    end

    Legend(fig[n_cases+1, 1], _labelled(ax1_ref, ax2_ref)...; orientation=:horizontal, nbanks=2, framevisible=true,
           tellwidth=false, tellheight=true)
    # Each heat map has two colour scales, one either side of lead time 0
    Colorbar(fig[n_cases+1, 2]; colormap=COLORMAP_ASSIM, limits=(0, 1), vertical=false,
        highclip=Makie.to_colormap(COLORMAP_ASSIM)[end], height=8, flipaxis=false,
        label="density / its $(round(Int, 100clip_quantile))th percentile")
    Label(fig[0, :];
        text="Event-based Bayesian forecast: ODE vs SDE truth (PDF + Z-score)",
        fontsize=FONT_SIZE + 2, halign=:center)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_forecast_skill_horizon(ode_T, sde_T, τ_L; sde_x23_T=nothing, outpath=nothing) -> Figure

Bar chart comparing forecast skill horizons for ODE and SDE truth cases.
"""
function plot_forecast_skill_horizon(ode_T, sde_T, τ_L; sde_x23_T=nothing, outpath=nothing)
    fig = Figure(; size=(PDF_COL, round(Int, PDF_COL * 500 / 600)), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1];
        xlabel="Case",
        ylabel="Skill horizon (time units past last observation)",
        title="Forecast skill horizon: error crosses σ_climate")

    labels = ["ODE truth\n(matched)", "SDE(x₁) truth"]
    vals = [ode_T, sde_T]
    colors = [COLOR_ODE, COLOR_SDE]
    if !isnothing(sde_x23_T)
        push!(labels, "SDE(x₂x₃) truth")
        push!(vals, sde_x23_T)
        push!(colors, COLOR_SDE_X23)
    end
    n = length(vals)

    barplot!(ax, 1:n, vals; color=colors, bar_labels=:y, label_formatter=x -> round(x, digits=1))
    ax.xticks = (1:n, labels)

    hlines!(ax, [τ_L];
        color=(:black, 0.6), linewidth=2.0, linestyle=:dash, label="Lyapunov time τ_L")

    ylims!(ax, 0, max(maximum(vals), τ_L) * 1.25)
    axislegend(ax; position=:rt)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_coverage_fraction(datasets, labels, colors, lyapunov_time;
                           coverage_level=0.68, outpath=nothing) -> Figure

Running coverage fraction: at each lead time T, the fraction of all forecast steps
up to T for which the truth lies within the posterior ±1σ interval.

One coloured line per case. Horizontal dashed line at `coverage_level` (default 0.68).
Vertical coloured lines at each case's T_coverage (last time running fraction ≥ 68%).
Vertical black dashed line at τ_L.
"""
function plot_coverage_fraction(datasets, labels, colors, lyapunov_time;
                                coverage_level=0.68, outpath=nothing)
    fig = Figure(; size=(PDF_COL, round(Int, PDF_COL * 420 / 1000)), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1];
        xlabel="Lead time (t.u.)",
        ylabel="Running coverage fraction",
        title="Forecast ±1σ coverage fraction vs lead time")

    for (ds, label, col) in zip(datasets, labels, colors)
        t_assim_end = isempty(ds.t_assim_dense) ? 0.0 : ds.t_assim_dense[end]
        lead_times = ds.t_forecast .- t_assim_end
        isempty(lead_times) && continue

        in_sigma = abs.(ds.mean_x1_forecast .- ds.x1_true_forecast) .<= ds.std_x1_forecast
        running_cov = cumsum(in_sigma) ./ (1:length(in_sigma))

        # Find last crossing ≥ coverage_level (T_coverage)
        t_cov = hasproperty(ds, :T_coverage) ? ds.T_coverage : NaN

        lines!(ax, lead_times, running_cov; color=col, linewidth=2.0, label=label)

        if !isnan(t_cov) && t_cov > 0.0
            vlines!(ax, [t_cov]; color=(col, 0.8), linewidth=1.2, linestyle=:solid)
        end
    end

    hlines!(ax, [coverage_level];
        color=(:black, 0.6), linewidth=1.5, linestyle=:dash,
        label="$(round(Int, coverage_level*100))% nominal")
    vlines!(ax, [lyapunov_time];
        color=(:black, 0.5), linewidth=1.5, linestyle=:dash,
        label="Lyapunov time τ_L")

    text!(ax, lyapunov_time, 1.0; text=rich("τ", subscript("L")), align=(:left, :top), offset=(4, 0))

    ylims!(ax, 0, 1.05)
    Legend(fig[2, 1], ax; orientation=:horizontal, framevisible=true,
           tellwidth=false, tellheight=true)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_coverage_zscore(datasets, labels, colors, lyapunov_time;
                         outpath=nothing) -> Figure

Single-panel plot showing, for each case:
  - Instantaneous z-score: |x_true - μ| / σ  (faint line)
  - Cumulative mean z-score: (1/N) Σ z(t')   (solid line)
plus a dashed horizontal reference at √(2/π) ≈ 0.80, the mean |z| of a calibrated
Gaussian. Lines fade after the cumulative mean first reaches it.
"""
function plot_coverage_zscore(datasets, labels, colors, lyapunov_time;
                              outpath=nothing)
    fig = Figure(; size=(PDF_COL, round(Int, PDF_COL * 420 / 1000)), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1];
        xlabel="Lead time (t.u.)",
        ylabel="Z-score (x₁)",
        title="Forecast z-score and cumulative mean")

    z_ref = sqrt(2 / π)   # E|z| for z ~ N(0,1)

    for (ds, label, col) in zip(datasets, labels, colors)
        t_assim_end = isempty(ds.t_assim_dense) ? 0.0 : ds.t_assim_dense[end]
        lead_times = ds.t_forecast .- t_assim_end
        isempty(lead_times) && continue

        z = abs.(ds.mean_x1_forecast .- ds.x1_true_forecast) ./ max.(ds.std_x1_forecast, 1e-6)
        cumz = cumsum(z) ./ (1:length(z))

        cross_idx = findfirst(cumz .>= z_ref)

        if isnothing(cross_idx)
            # Never crosses — plot full lines normally
            lines!(ax, lead_times, z;    color=(col, 0.3), linewidth=0.8)
            lines!(ax, lead_times, cumz; color=col,        linewidth=2.0, label=label)
        else
            t_cross = lead_times[cross_idx]
            # Before crossing
            lines!(ax, lead_times[1:cross_idx], z[1:cross_idx];
                   color=(col, 0.3), linewidth=0.8)
            lines!(ax, lead_times[1:cross_idx], cumz[1:cross_idx];
                   color=col, linewidth=2.0, label=label)
            # After crossing — 60% opacity
            lines!(ax, lead_times[cross_idx:end], z[cross_idx:end];
                   color=(col, 0.18), linewidth=0.8)
            lines!(ax, lead_times[cross_idx:end], cumz[cross_idx:end];
                   color=(col, 0.6), linewidth=2.0)
            # Vertical marker at crossing
            vlines!(ax, [t_cross]; color=(col, 0.8), linewidth=1.2, linestyle=:solid)
        end
    end

    hlines!(ax, [z_ref]; color=(:black, 0.6), linewidth=1.5, linestyle=:dash,
        label="√(2/π) ≈ 0.80")
    vlines!(ax, [lyapunov_time]; color=(:black, 0.5), linewidth=1.5, linestyle=:dash,
        label="Lyapunov time τ_L")

    text!(ax, lyapunov_time, 4.8; text=rich("τ", subscript("L")), align=(:left, :top), offset=(4, 0))

    ylims!(ax, 0, 5)
    Legend(fig[2, 1], ax; orientation=:horizontal, framevisible=true,
           tellwidth=false, tellheight=true)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end
