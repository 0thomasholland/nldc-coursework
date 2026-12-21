# ---------------------------------------------------------------------------
# Section 2: SDE ensemble and phase-plane plots
# ---------------------------------------------------------------------------

"""
    plot_sde_ensemble(t, sol_det, ensemble, σ_vals; outpath=nothing) -> Figure

Overlay deterministic trajectory with SDE ensembles at different noise levels
(x₁ component). One panel per noise amplitude, shaded light to dark with increasing σ.
"""
function plot_sde_ensemble(t, sol_det, ensemble, σ_vals; ensemble_color=COLOR_SDE, outpath=nothing)
    n_σ = length(σ_vals)
    fig = Figure(; size=(PDF_THIRD, round(Int, PDF_THIRD * 350 * n_σ / 1200)), fontsize=FONT_SIZE)
    # Mix the case colour towards white (w < 0) or black (w > 0): light to dark with σ
    base = Makie.to_color(ensemble_color)
    rgb = (base.r, base.g, base.b)
    shades = [Makie.RGBf(((1 - abs(w)) .* rgb .+ max(-w, 0))...)
              for w in range(-0.6, 0.45; length=n_σ)]
    ax_ref = nothing
    for (iσ, σ) in enumerate(σ_vals)
        ax = Axis(fig[iσ, 1]; xlabel="t (t.u.)", ylabel="x₁",
            title="SDE ensemble, σ = $σ  (N=$(size(ensemble[iσ],2)))")
        for traj in eachcol(ensemble[iσ])
            valid = .!isnan.(traj)
            any(valid) && lines!(ax, t[valid], traj[valid]; linewidth=0.5, color=(shades[iσ], 0.3))
        end
        lines!(ax, t, sol_det; linewidth=1.5, color=COLOR_TRUTH, linestyle=:dash, label="deterministic")
        isnothing(ax_ref) && (ax_ref = ax)
    end
    !isnothing(ax_ref) && Legend(fig[n_σ+1, 1], ax_ref; orientation=:horizontal,
        framevisible=true, tellwidth=false, tellheight=true)
    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_sde_divergence_3d(ensemble_trajs, det_traj=nothing; outpath=nothing) -> Figure

3D plot showing divergence of a few SDE trajectories from the same initial condition.
"""
function plot_sde_divergence_3d(ensemble_trajs, det_traj=nothing; ensemble_color=COLOR_SDE, outpath=nothing)
    fig = Figure(; size=(PDF_FULL, round(Int, PDF_FULL * 800/900)), fontsize=FONT_SIZE)
    ax = Axis3(fig[1, 1];
        xlabel="x₁", ylabel="x₂", zlabel="x₃",
        title="SDE Divergence from Identical Initial Conditions")

    if !isnothing(det_traj)
        lines!(ax, det_traj[1, :], det_traj[2, :], det_traj[3, :];
            color=(:black, 0.8), linewidth=2.0, linestyle=:dash, label="deterministic")
    end

    n_plot = length(ensemble_trajs)
    alphas = range(0.5, 1.0; length=max(n_plot, 1))
    for i in 1:n_plot
        traj = ensemble_trajs[i]
        lines!(ax, traj[1, :], traj[2, :], traj[3, :];
            color=(ensemble_color, alphas[i]), linewidth=1.5, label="stochastic $i")
    end

    if n_plot > 0
        u0 = ensemble_trajs[1][:, 1]
        scatter!(ax, [u0[1]], [u0[2]], [u0[3]];
            color=COLOR_MARKER, strokecolor=:black, strokewidth=2, markersize=16, label="start")
    end

    Legend(fig[2, 1], ax; orientation=:horizontal, framevisible=true,
        tellwidth=false, tellheight=true)
    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_sde_spread(t, ensemble_x1, σ_vals; outpath=nothing) -> Figure

Plot the ensemble spread (std of x₁ across members) vs time for each noise level.
Log-scale y-axis shows the exponential divergence phase and saturation.
"""
function plot_sde_spread(t, ensemble_x1, σ_vals; outpath=nothing)
    fig = Figure(; size=(PDF_THIRD, round(Int, PDF_THIRD * 450/900)), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1]; xlabel="t (t.u.)", ylabel="std(x₁) over ensemble",
        title="Ensemble spread vs time (log scale)",
        yscale=log10)
    for (iσ, σ) in enumerate(σ_vals)
        mat = ensemble_x1[iσ]
        spread = [
            let col = mat[i, :]
                any(isnan.(col)) ? NaN : std(col)
            end
            for i in 1:size(mat, 1)
        ]
        valid = .!isnan.(spread) .& (spread .> 0)
        lines!(ax, t[valid], spread[valid]; color=(COLOR_ENSEMBLE, ENSEMBLE_ALPHAS[iσ]), linewidth=1.5,
            label="σ=$σ")
    end
    Legend(fig[2, 1], ax; orientation=:horizontal, framevisible=true,
        tellwidth=false, tellheight=true)
    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_recurrence_hist(intervals_det, intervals_sde_list, σ_vals; outpath=nothing) -> Figure
"""
function plot_recurrence_hist(intervals_det, intervals_sde_list, σ_vals; outpath=nothing)
    fig = Figure(; size=(PDF_THIRD, round(Int, PDF_THIRD * 400/1200)), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1]; xlabel="Inter-event interval (t.u.)", ylabel="Count",
        title="Stick-slip recurrence statistics")
    edges = range(0, maximum(intervals_det) * 1.5; length=40)
    hist!(ax, intervals_det; bins=edges, color=(COLOR_ODE, 0.7), label="deterministic")
    for (i, ivls) in enumerate(intervals_sde_list)
        hist!(ax, ivls; bins=edges, color=(COLOR_ENSEMBLE, ENSEMBLE_ALPHAS[i]), label="σ=$(σ_vals[i])")
    end
    Legend(fig[2, 1], ax; orientation=:horizontal, framevisible=true,
        tellwidth=false, tellheight=true)
    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_phase_plane_push(snapshot_clouds, snapshot_times, det_traj, u0_push;
                          outpath=nothing) -> Figure

Phase-plane portrait of a distribution pushed forward from a single attractor point.

- `snapshot_clouds`: vector of length n_snaps, each a (3 × N_ensemble) matrix.
- `snapshot_times`: corresponding times (for panel titles).
- `det_traj`: (3 × n_long) deterministic attractor shown as grey background.
- `u0_push`: (3,) initial condition plotted as a gold star.

Produces n_snaps rows × 4 columns (three 2D projections + 3D scatter).
"""
function plot_phase_plane_push(snapshot_clouds, snapshot_times, det_traj, u0_push;
    outpath=nothing)
    n_snaps = length(snapshot_clouds)
    plane_defs = [
        (1, 2, "x₁", "x₂"),
        (1, 3, "x₁", "x₃"),
        (2, 3, "x₂", "x₃"),
    ]

    fig = Figure(; size=(PDF_FULL, round(Int, PDF_FULL * 320 * n_snaps / 1400)), fontsize=FONT_SIZE)

    # Per-plane axis limits from attractor (shared across rows)
    lims = map(plane_defs) do (ia, ib, _, _)
        lo_a = minimum(det_traj[ia, :]) - 0.3
        hi_a = maximum(det_traj[ia, :]) + 0.3
        lo_b = minimum(det_traj[ib, :]) - 0.3
        hi_b = maximum(det_traj[ib, :]) + 0.3
        (lo_a, hi_a, lo_b, hi_b)
    end

    # Global x₃ range for depth colormap
    x3_all = vcat([cloud[3, :] for cloud in snapshot_clouds]...)
    x3_lo, x3_hi = minimum(x3_all), maximum(x3_all)

    for (row, (cloud, tval)) in enumerate(zip(snapshot_clouds, snapshot_times))
        tstr = "t = $(round(tval, digits=1))"

        # ── 2D phase-plane columns ────────────────────────────────────────
        for (col, ((ia, ib, xl, yl), (lo_a, hi_a, lo_b, hi_b))) in
            enumerate(zip(plane_defs, lims))

            ax = Axis(fig[row, col];
                xlabel=xl, ylabel=yl,
                title=row == 1 ? "$(xl)–$(yl)  ($tstr)" : tstr,
                titlesize=FONT_SIZE)

            lines!(ax, det_traj[ia, :], det_traj[ib, :];
                color=(:grey70, 0.35), linewidth=0.6)
            scatter!(ax, cloud[ia, :], cloud[ib, :];
                color=(COLOR_ENSEMBLE, 0.35), markersize=4)

            if row == 1
                scatter!(ax, [u0_push[ia]], [u0_push[ib]];
                    color=COLOR_MARKER, strokecolor=:black, strokewidth=1.5,
                    markersize=12, marker=:star5)
            end

            xlims!(ax, lo_a, hi_a)
            ylims!(ax, lo_b, hi_b)
        end

        # ── 3D scatter coloured by x₃ depth ──────────────────────────────
        ax3 = Axis3(fig[row, 4];
            xlabel="x₁", ylabel="x₂", zlabel="x₃",
            title=row == 1 ? "3D  ($tstr)" : tstr,
            titlesize=FONT_SIZE,
            azimuth=1.3π, elevation=0.15π)

        lines!(ax3, det_traj[1, :], det_traj[2, :], det_traj[3, :];
            color=(:grey60, 0.25), linewidth=0.5)

        sc = scatter!(ax3, cloud[1, :], cloud[2, :], cloud[3, :];
            color=cloud[3, :], colormap=COLORMAP_PHASE,
            colorrange=(x3_lo, x3_hi),
            markersize=4, alpha=0.5)

        if row == 1
            scatter!(ax3, [u0_push[1]], [u0_push[2]], [u0_push[3]];
                color=COLOR_MARKER, strokecolor=:black, strokewidth=1.5,
                markersize=12, marker=:star5)
            Colorbar(fig[1, 5], sc; label="x₃", height=Relative(0.6))
        end
    end

    Label(fig[0, :];
        text="Distribution pushed forward from attractor point (σ = stochastic)",
        fontsize=FONT_SIZE + 1, halign=:center)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end
