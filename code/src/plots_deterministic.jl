# ---------------------------------------------------------------------------
# Section 1: Deterministic analysis plots
# ---------------------------------------------------------------------------

"""
    plot_timeseries(t, sol; outpath=nothing) -> Figure

Three-panel figure: x₁(t), x₂(t), x₃(t) time series. Cropped to post-transient window.
"""
function plot_timeseries(t, sol; outpath=nothing)
    fig = Figure(; size=(PDF_THIRD, round(Int, PDF_THIRD * 800 / 1200)), fontsize=FONT_SIZE)
    labels = ["x₁ (log slip velocity)", "x₂ (shear stress)", "x₃ (friction state)"]

    # Crop to post-transient window where stick-slip is legible
    t_min, t_max = 400.0, 650.0
    mask = (t .>= t_min) .& (t .<= t_max)
    t_crop = t[mask]
    sol_crop = sol[:, mask]

    for i in 1:3
        ax = Axis(fig[i, 1]; xlabel="t (t.u.)", ylabel=labels[i])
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
    ax = Axis(fig[1, 1]; xlabel="t (t.u.)", ylabel="λᵢ",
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
    plot_autocorr(x, dt; theiler_zero, theiler_efold, max_lag_time=100.0, outpath=nothing) -> Figure

ACF of x₁ vs lag in time units, computed from the saved trajectory `x` (sampling
interval `dt`), with horizontal reference lines at 0 and 1/e and vertical markers at
the 1/e and first zero-crossing lags (`theiler_*`, in samples). The default lag range
covers the returns near 40 and 80 t.u.
"""
function plot_autocorr(x, dt; theiler_zero, theiler_efold, max_lag_time=100.0, outpath=nothing)
    n = length(x)
    max_lag = min(round(Int, max_lag_time / dt), n ÷ 2)
    x̄ = mean(x); xc = x .- x̄; var_x = dot(xc, xc)
    lags = 0:max_lag
    acf  = [dot(@view(xc[1:n-lag]), @view(xc[lag+1:n])) / var_x for lag in lags]

    fig = Figure(; size=(PDF_HALF, round(Int, PDF_HALF * 500 / 800)), fontsize=FONT_SIZE)
    ax  = Axis(fig[1, 1]; xlabel="lag (t.u.)", ylabel="ACF(x₁)",
        title="Autocorrelation of x₁")
    lines!(ax, lags .* dt, acf; color=COLOR_ODE, linewidth=1.2, label="ACF(x₁)")
    hlines!(ax, [0.0];        color=:black, linestyle=:dash, linewidth=1,   label="0")
    hlines!(ax, [1/exp(1)];   color=:gray,  linestyle=:dot,  linewidth=1,   label="1/e")
    vlines!(ax, [theiler_efold * dt]; color=COLOR_ENSEMBLE, linewidth=1.5, linestyle=:dash,
        label="1/e lag, $(round(theiler_efold * dt, digits=1)) t.u.")
    vlines!(ax, [theiler_zero * dt];  color=COLOR_SDE,      linewidth=1.5, linestyle=:dash,
        label="first zero crossing, $(round(theiler_zero * dt, digits=1)) t.u.")
    xlims!(ax, 0, max_lag * dt)
    Legend(fig[2, 1], ax; orientation=:horizontal, framevisible=true,
        tellwidth=false, tellheight=true)
    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_theiler_sweep(windows, d2_vals, d2_se_vals;
                       theiler_zero, theiler_efold, τ_L=nothing, outpath=nothing) -> Figure

d₂ vs Theiler window, with ±1σ OLS slope error bars unless `d2_se_vals` is `nothing`. All windows and lags are in time
units. The zero-crossing lag, the 1/e lag and the Lyapunov time are marked only where
they fall inside the swept range.
"""
function plot_theiler_sweep(windows, d2_vals, d2_se_vals;
        theiler_zero, theiler_efold, τ_L=nothing, outpath=nothing)
    fig = Figure(; size=(PDF_HALF, round(Int, PDF_HALF * 500 / 800)), fontsize=FONT_SIZE)
    ax  = Axis(fig[1, 1]; xlabel="Theiler window (t.u.)", ylabel="d₂", xscale=log10,
        xticks=[m * 10^k for k in 0:4 for m in (1, 2, 5)],
        title="Correlation dimension vs Theiler window")

    valid = .!isnan.(d2_vals)
    tv    = windows[valid]
    dv    = d2_vals[valid]
    has_se = !isnothing(d2_se_vals)
    lines!(ax, tv, dv;   color=(COLOR_ODE, 0.4), linewidth=1)
    scatter!(ax, tv, dv; color=COLOR_ODE, markersize=7, label=has_se ? "d₂ (±1σ slope error)" : "d₂")
    has_se && errorbars!(ax, tv, dv, d2_se_vals[valid]; color=(COLOR_ODE, 0.5), whiskerwidth=6)

    in_range(w) = !isnothing(w) && 0.99minimum(tv) <= w <= 1.01maximum(tv)
    in_range(theiler_zero) && vlines!(ax, [theiler_zero]; color=COLOR_SDE, linewidth=1.5,
        linestyle=:dash, label="first zero crossing, $(round(theiler_zero, digits=1)) t.u.")
    in_range(theiler_efold) && vlines!(ax, [theiler_efold]; color=COLOR_ENSEMBLE, linewidth=1.5,
        linestyle=:dash, label="1/e lag, $(round(theiler_efold, digits=1)) t.u.")
    in_range(τ_L) && vlines!(ax, [τ_L]; color=:gray, linewidth=1.2, linestyle=:dot,
        label="τ_L ≈ $(round(Int, τ_L)) t.u.")
    Legend(fig[2, 1], ax; orientation=:horizontal, framevisible=true,
        tellwidth=false, tellheight=true)
    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_local_slope(ε, slope, se; fits, outpath=nothing) -> Figure

Local slope of the correlation sum against ε, with standard errors. Each entry of `fits`
is `(lo, hi, d₂, colour, label)` and is drawn as a shaded range with its fitted slope.
"""
function plot_local_slope(ε, slope, se; fits, outpath=nothing)
    fig = Figure(; size=(PDF_HALF, round(Int, PDF_HALF * 560 / 800)), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1]; xlabel="ε", ylabel="local slope of log C(ε)", xscale=log10,
        title="Correlation dimension against scale")
    for (lo, hi, d, colour, label) in fits
        vspan!(ax, lo, hi; color=(colour, 0.12))
        lines!(ax, [lo, hi], [d, d]; color=colour, linewidth=2, label)
    end
    ok = .!isnan.(slope)
    errorbars!(ax, ε[ok], slope[ok], se[ok]; color=(:black, 0.6), whiskerwidth=5)
    scatter!(ax, ε[ok], slope[ok]; color=:black, markersize=6, label="local slope (±1 SE)")
    Legend(fig[2, 1], ax; orientation=:vertical, framevisible=true, tellwidth=false, tellheight=true)
    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end
