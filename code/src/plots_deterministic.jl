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
    plot_correlation_dim(logε, logC, slope_region, d₂; theiler=0, outpath=nothing) -> Figure
"""
function plot_correlation_dim(logε, logC, slope_region, d₂; theiler=0, outpath=nothing)
    fig = Figure(; size=(PDF_HALF, round(Int, PDF_HALF * 600 / 800)), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1]; xlabel="log₁₀(ε)", ylabel="log₁₀ C(ε)",
        title="Correlation Dimension (Theiler=$theiler, d₂=$(round(d₂, digits=3)))")
    scatter!(ax, logε, logC; color=COLOR_ODE, markersize=6)
    if !isnothing(slope_region)
        lines!(ax, logε[slope_region], logC[slope_region]; color=COLOR_SDE, linewidth=2,
            label="slope = $(round(d₂, digits=3))")
        axislegend(ax; position=:lt)
    end
    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end
