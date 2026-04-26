# ---------------------------------------------------------------------------
# Section 1: Deterministic analysis plots
# ---------------------------------------------------------------------------

"""
    plot_timeseries(t, sol; outpath=nothing) -> Figure

Three-panel figure: x₁(t), x₂(t), x₃(t) time series. Cropped to post-transient window.
"""
function plot_timeseries(t, sol; outpath=nothing)
    fig = Figure(; size=(PDF_THIRD, round(Int, PDF_THIRD * 800 / 1200)), fontsize=FONT_SIZE)
    labels = ["x₁ (log velocity)", "x₂ (state variable 1)", "x₃ (state variable 2)"]

    # Crop to post-transient window where stick-slip is legible
    t_min, t_max = 400.0, 650.0
    mask = (t .>= t_min) .& (t .<= t_max)
    t_crop = t[mask]
    sol_crop = sol[:, mask]

    for i in 1:3
        ax = Axis(fig[i, 1]; xlabel="t", ylabel=labels[i])
        lines!(ax, t_crop, sol_crop[i, :]; linewidth=0.8, color=(COLOR_ODE, 0.8))
    end
    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_attractor(sol; outpath=nothing) -> Figure

3D line plot of the attractor trajectory.
"""
function plot_attractor(sol; outpath=nothing)
    fig = Figure(; size=(PDF_HALF, round(Int, PDF_HALF * 800 / 900)), fontsize=FONT_SIZE)
    ax = Axis3(fig[1, 1];
        xlabel="x₁", ylabel="x₂", zlabel="x₃",
        title="Spring-Slider Attractor")
    lines!(ax, sol[1, :], sol[2, :], sol[3, :];
        color=(COLOR_ENSEMBLE, 0.5), linewidth=0.5)
    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_lyapunov(λ_history; outpath=nothing) -> Figure

Convergence of the three Lyapunov exponents over time.
`λ_history`: (n_steps × 3) matrix.
"""
function plot_lyapunov(λ_history; dt_reortho=1.0, transient=400.0, outpath=nothing)
    n = size(λ_history, 1)
    t = transient .+ dt_reortho .* (1:n)
    fig = Figure(; size=(PDF_THIRD, round(Int, PDF_THIRD * 500 / 900)), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1]; xlabel="t", ylabel="λᵢ",
        title="Lyapunov Exponent Convergence")
    for i in 1:3
        lines!(ax, t, λ_history[:, i]; color=STATE_COLORS[i], linewidth=1.5,
            label="λ$i = $(round(λ_history[end,i], digits=4))")
    end
    hlines!(ax, [0.0]; color=:black, linestyle=:dash, linewidth=1)
    axislegend(ax; position=:rt)
    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_correlation_dim(logε, logC, slope_region, d₂;
                         local_slope=nothing, theiler=0, outpath=nothing) -> Figure

Two-panel figure:
  - Left:  log₁₀ C(ε) vs log₁₀ ε with the detected scaling region highlighted
  - Right: local slope d(logC)/d(logε) vs log₁₀ ε showing the plateau used for fitting.
           The plateau panel is only shown when `local_slope` is provided.
"""
function plot_correlation_dim(logε, logC, slope_region, d₂;
    local_slope=nothing, theiler=0, outpath=nothing)

    has_slope = !isnothing(local_slope)
    ncols = has_slope ? 2 : 1
    fig = Figure(; size=(PDF_HALF * ncols, round(Int, PDF_HALF * 600 / 800)), fontsize=FONT_SIZE)

    # ── Left: log-log C(ε) ──────────────────────────────────────────────────
    ax = Axis(fig[1, 1];
        xlabel="log₁₀(ε)", ylabel="log₁₀ C(ε)",
        title="Correlation integral  (Theiler=$theiler)")
    scatter!(ax, logε, logC; color=(COLOR_ODE, 0.6), markersize=5, label="C(ε)")
    if !isnothing(slope_region)
        lines!(ax, logε[slope_region], logC[slope_region];
            color=COLOR_SDE, linewidth=2.5,
            label="scaling region  d₂=$(round(d₂, digits=3))")
        axislegend(ax; position=:lt)
    end

    # ── Right: local slope plateau ───────────────────────────────────────────
    if has_slope
        ax2 = Axis(fig[1, 2];
            xlabel="log₁₀(ε)", ylabel="local slope  d(log C)/d(log ε)",
            title="Scaling region detection")
        valid = .!isnan.(local_slope)
        scatter!(ax2, logε[valid], local_slope[valid];
            color=(COLOR_ODE, 0.6), markersize=5, label="local slope")
        if !isnothing(slope_region)
            # Highlight the selected window
            xs = logε[slope_region]
            ys = local_slope[slope_region]
            valid_sr = .!isnan.(ys)
            scatter!(ax2, xs[valid_sr], ys[valid_sr];
                color=COLOR_SDE, markersize=7, label="scaling region")
            hlines!(ax2, [d₂];
                color=(COLOR_SDE, 0.5), linewidth=1.5, linestyle=:dash,
                label="d₂ = $(round(d₂, digits=3))")
        end
        axislegend(ax2; position=:rt)
    end

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_autocorr(x; theiler_zero, theiler_efold, outpath=nothing) -> Figure

ACF vs lag with horizontal reference lines at 0 and 1/e, and vertical markers
for both Theiler window choices (zero-crossing and 1/e crossing).
"""
function plot_autocorr(x; theiler_zero, theiler_efold, outpath=nothing)
    n = length(x)
    max_lag = min(max(theiler_efold * 3, 200), n ÷ 2)
    x̄ = mean(x); xc = x .- x̄; var_x = dot(xc, xc)
    lags = 1:max_lag
    acf  = [dot(@view(xc[1:n-lag]), @view(xc[lag+1:n])) / var_x for lag in lags]

    fig = Figure(; size=(PDF_HALF, round(Int, PDF_HALF * 500 / 800)), fontsize=FONT_SIZE)
    ax  = Axis(fig[1, 1]; xlabel="lag (samples)", ylabel="ACF(x₁)",
        title="Autocorrelation — Theiler window comparison")
    lines!(ax, collect(lags), acf; color=COLOR_ODE, linewidth=1.2, label="ACF(x₁)")
    hlines!(ax, [0.0];        color=:black, linestyle=:dash, linewidth=1,   label="0")
    hlines!(ax, [1/exp(1)];   color=:gray,  linestyle=:dot,  linewidth=1,   label="1/e")
    vlines!(ax, [theiler_zero];  color=COLOR_SDE,      linewidth=1.5, linestyle=:dash,
        label="zero-crossing  T=$theiler_zero")
    vlines!(ax, [theiler_efold]; color=COLOR_ENSEMBLE, linewidth=1.5, linestyle=:dash,
        label="1/e crossing  T=$theiler_efold")
    axislegend(ax; position=:rt)
    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_theiler_sweep(theiler_vals, d2_vals, d2_se_vals;
                       theiler_zero, theiler_efold, τ_L=nothing, outpath=nothing) -> Figure

d₂ vs Theiler window (samples) with ±1σ OLS slope error bars.  Vertical lines
mark the zero-crossing window, the 1/e window, and optionally the Lyapunov time.
A plateau in d₂ as Theiler grows indicates the dimension estimate is robust.
"""
function plot_theiler_sweep(theiler_vals, d2_vals, d2_se_vals;
        theiler_zero, theiler_efold, τ_L=nothing, outpath=nothing)
    fig = Figure(; size=(PDF_HALF, round(Int, PDF_HALF * 500 / 800)), fontsize=FONT_SIZE)
    ax  = Axis(fig[1, 1]; xlabel="Theiler window (samples)", ylabel="d₂",
        title="Correlation dimension vs Theiler window")

    valid = .!isnan.(d2_vals)
    tv    = theiler_vals[valid]
    dv    = d2_vals[valid]
    sv    = d2_se_vals[valid]
    lines!(ax, tv, dv;   color=(COLOR_ODE, 0.4), linewidth=1)
    scatter!(ax, tv, dv; color=COLOR_ODE, markersize=7)
    errorbars!(ax, tv, dv, sv; color=(COLOR_ODE, 0.5), whiskerwidth=6)

    vlines!(ax, [theiler_zero];  color=COLOR_SDE,      linewidth=1.5, linestyle=:dash,
        label="zero-crossing  T=$theiler_zero")
    vlines!(ax, [theiler_efold]; color=COLOR_ENSEMBLE, linewidth=1.5, linestyle=:dash,
        label="1/e crossing  T=$theiler_efold")
    isnothing(τ_L) || vlines!(ax, [τ_L]; color=:gray, linewidth=1.2, linestyle=:dot,
        label="τ_L ≈ $(round(Int, τ_L)) samples")
    axislegend(ax; position=:rt)
    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end
