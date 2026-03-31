using CairoMakie, Statistics

# ---------------------------------------------------------------------------
# Shared plot helpers
# ---------------------------------------------------------------------------

const FIG_RESOLUTION = (1400, 1050)
const FONT_SIZE = 14

function _fig_ax(layout=(1, 1); resolution=FIG_RESOLUTION)
    fig = Figure(; size=resolution, fontsize=FONT_SIZE)
    axes = [Axis(fig[i, j]) for i in 1:layout[1], j in 1:layout[2]]
    return fig, axes
end

# ---------------------------------------------------------------------------
# Section 1: Deterministic analysis
# ---------------------------------------------------------------------------

"""
    plot_timeseries(t, sol; outpath=nothing) -> Figure

Four-panel figure: x₁(t), x₂(t), x₃(t) time series.
"""
function plot_timeseries(t, sol; outpath=nothing)
    fig = Figure(; size=(1200, 800), fontsize=FONT_SIZE)
    labels = ["x₁ (log velocity)", "x₂ (state variable 1)", "x₃ (state variable 2)"]
    for i in 1:3
        ax = Axis(fig[i, 1]; xlabel="t", ylabel=labels[i])
        lines!(ax, t, sol[i, :]; linewidth=0.8, color=(:royalblue, 0.8))
    end
    isnothing(outpath) || save(outpath, fig)
    return fig
end

"""
    plot_attractor(sol; outpath=nothing) -> Figure

3D line plot of the attractor trajectory.
"""
function plot_attractor(sol; outpath=nothing)
    fig = Figure(; size=(900, 800), fontsize=FONT_SIZE)
    ax = Axis3(fig[1, 1];
        xlabel="x₁", ylabel="x₂", zlabel="x₃",
        title="Spring-Slider Attractor")
    lines!(ax, sol[1, :], sol[2, :], sol[3, :];
        color=(:steelblue, 0.5), linewidth=0.5)
    isnothing(outpath) || save(outpath, fig)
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
    fig = Figure(; size=(900, 500), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1]; xlabel="t", ylabel="λᵢ",
        title="Lyapunov Exponent Convergence")
    colors = [:crimson, :royalblue, :forestgreen]
    for i in 1:3
        lines!(ax, t, λ_history[:, i]; color=colors[i], linewidth=1.5,
            label="λ$i = $(round(λ_history[end,i], digits=4))")
    end
    hlines!(ax, [0.0]; color=:black, linestyle=:dash, linewidth=1)
    axislegend(ax; position=:rt)
    isnothing(outpath) || save(outpath, fig)
    return fig
end

"""
    plot_correlation_dim(logε, logC, slope_region, d₂; theiler=0, outpath=nothing) -> Figure
"""
function plot_correlation_dim(logε, logC, slope_region, d₂; theiler=0, outpath=nothing)
    fig = Figure(; size=(800, 600), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1]; xlabel="log₁₀(ε)", ylabel="log₁₀ C(ε)",
        title="Correlation Dimension (Theiler=$theiler, d₂=$(round(d₂, digits=3)))")
    scatter!(ax, logε, logC; color=:royalblue, markersize=6)
    # Highlight scaling region
    lines!(ax, logε[slope_region], logC[slope_region]; color=:crimson, linewidth=2,
        label="slope = $(round(d₂, digits=3))")
    axislegend(ax)
    isnothing(outpath) || save(outpath, fig)
    return fig
end

# ---------------------------------------------------------------------------
# Section 2: SDE ensemble
# ---------------------------------------------------------------------------

"""
    plot_sde_ensemble(t, sol_det, ensemble, σ_vals; outpath=nothing) -> Figure

Overlay deterministic trajectory with SDE ensembles at different noise levels
(x₁ component). One panel per noise amplitude.
"""
function plot_sde_ensemble(t, sol_det, ensemble, σ_vals; outpath=nothing)
    n_σ = length(σ_vals)
    fig = Figure(; size=(1200, 350 * n_σ), fontsize=FONT_SIZE)
    for (iσ, σ) in enumerate(σ_vals)
        ax = Axis(fig[iσ, 1]; xlabel="t", ylabel="x₁",
            title="SDE ensemble, σ = $σ  (N=$(size(ensemble[iσ],2)))")
        for traj in eachcol(ensemble[iσ])
            # Skip NaN values (truncated trajectories)
            valid = .!isnan.(traj)
            any(valid) && lines!(ax, t[valid], traj[valid]; linewidth=0.5, color=(:steelblue, 0.3))
        end
        lines!(ax, t, sol_det; linewidth=1.5, color=:crimson, label="deterministic")
        axislegend(ax; position=:lt)
    end
    isnothing(outpath) || save(outpath, fig)
    return fig
end

"""
    plot_sde_divergence_3d(ensemble_trajs, det_traj=nothing; outpath=nothing) -> Figure

3D plot showing divergence of a few SDE trajectories from the same initial condition.
"""
function plot_sde_divergence_3d(ensemble_trajs, det_traj=nothing; outpath=nothing)
    fig = Figure(; size=(900, 800), fontsize=FONT_SIZE)
    ax = Axis3(fig[1, 1];
        xlabel="x₁", ylabel="x₂", zlabel="x₃",
        title="SDE Divergence from Identical Initial Conditions")

    # Plot deterministic trajectory first if provided
    if !isnothing(det_traj)
        lines!(ax, det_traj[1, :], det_traj[2, :], det_traj[3, :];
            color=(:black, 0.8), linewidth=2.0, linestyle=:dash, label="deterministic")
    end

    colors = [:crimson, :royalblue, :forestgreen]
    n_plot = min(length(ensemble_trajs), length(colors))

    for i in 1:n_plot
        traj = ensemble_trajs[i]
        lines!(ax, traj[1, :], traj[2, :], traj[3, :];
            color=(colors[i], 0.8), linewidth=1.5, label="stochastic $i")
    end

    if n_plot > 0
        u0 = ensemble_trajs[1][:, 1]
        scatter!(ax, [u0[1]], [u0[2]], [u0[3]];
            color=:gold, strokecolor=:black, strokewidth=2, markersize=16, label="start")
    end

    axislegend(ax)
    isnothing(outpath) || save(outpath, fig)
    return fig
end

"""
    plot_sde_spread(t, ensemble_x1, σ_vals; outpath=nothing) -> Figure

Plot the ensemble spread (std of x₁ across members) vs time for each noise level.
Log-scale y-axis shows the exponential divergence phase and saturation at the
attractor scale. Useful for relating noise amplitude to Lyapunov divergence.
"""
function plot_sde_spread(t, ensemble_x1, σ_vals; outpath=nothing)
    fig = Figure(; size=(900, 450), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1]; xlabel="t", ylabel="std(x₁) over ensemble",
        title="Ensemble spread vs time (log scale)",
        yscale=log10)
    colors = [:steelblue, :forestgreen, :darkorange]
    for (iσ, σ) in enumerate(σ_vals)
        mat = ensemble_x1[iσ]
        # Compute std at each time step (skip columns with NaN)
        spread = [
            let col = mat[i, :]
                any(isnan.(col)) ? NaN : std(col)
            end
            for i in 1:size(mat, 1)
        ]
        valid = .!isnan.(spread) .& (spread .> 0)
        lines!(ax, t[valid], spread[valid]; color=colors[iσ], linewidth=1.5,
            label="σ=$σ")
    end
    axislegend(ax; position=:lt)
    isnothing(outpath) || save(outpath, fig)
    return fig
end

"""
    plot_recurrence_hist(intervals_det, intervals_sde_list, σ_vals; outpath=nothing) -> Figure
"""
function plot_recurrence_hist(intervals_det, intervals_sde_list, σ_vals; outpath=nothing)
    n_σ = length(σ_vals)
    fig = Figure(; size=(1200, 400), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1]; xlabel="Inter-event interval", ylabel="Count",
        title="Stick-slip recurrence statistics")
    edges = range(0, maximum(intervals_det) * 1.5; length=40)
    hist!(ax, intervals_det; bins=edges, color=(:crimson, 0.7), label="deterministic")
    colors = [:steelblue, :forestgreen, :darkorange]
    for (i, ivls) in enumerate(intervals_sde_list)
        hist!(ax, ivls; bins=edges, color=(colors[i], 0.4), label="σ=$(σ_vals[i])")
    end
    axislegend(ax)
    isnothing(outpath) || save(outpath, fig)
    return fig
end

# ---------------------------------------------------------------------------
# Section 3 & 4: Bayesian assimilation
# ---------------------------------------------------------------------------

"""
    plot_assimilation(t_obs, prior_history, posterior_history,
                      x1_nodes, x_true_obs; title="", outpath=nothing) -> Figure

Two-panel figure showing the Bayesian DA cycle on the x₁ marginal:
  - Top panel: prediction step (prior before each analysis) as a heatmap over time.
  - Bottom panel: analysis step (posterior after each observation) as a heatmap.
Both panels overlay the true trajectory and observation dots.
"""
function plot_assimilation(t_obs, prior_marg_history, post_marg_history,
    x1_nodes, x_true_x1; title="", t_prior=nothing, t_post=nothing,
    det_line=nothing, sde_line=nothing, outpath=nothing)
    n_obs = length(t_obs)
    fig = Figure(; size=(max(800, 120 * n_obs), 700), fontsize=FONT_SIZE)

    # Determine shared y-axis range from probability mass in both datasets
    all_mass = vec(sum(hcat(prior_marg_history..., post_marg_history...), dims=2))
    threshold = 0.005 * maximum(all_mass)
    active = x1_nodes[all_mass.>threshold]
    if isempty(active)
        ylo, yhi = x1_nodes[1], x1_nodes[end]
    else
        pad = max(0.3 * (active[end] - active[1]), 0.3)
        ylo = active[1] - pad
        yhi = active[end] + pad
    end

    title_suffix = isempty(title) ? "" : " — $title"

    # ── Panel 1: prediction (prior) marginal ─────────────────────────────────
    ax_prior = Axis(fig[1, 1]; xlabel="t", ylabel="x₁",
        title="Prediction step: prior p(x₁)$title_suffix")
    t_prior_hm = isnothing(t_prior) ? t_obs : t_prior
    prior_mat = Matrix(hcat(prior_marg_history...)')
    heatmap!(ax_prior, t_prior_hm, x1_nodes, prior_mat; colormap=:Blues)
    ylims!(ax_prior, ylo, yhi)
    if !isnothing(det_line)
        lines!(ax_prior, det_line[1], det_line[2]; color=(:black, 0.6), linewidth=1.2, label="deterministic")
    end
    if !isnothing(sde_line)
        lines!(ax_prior, sde_line[1], sde_line[2]; color=(:crimson, 0.8), linewidth=1.2, label="SDE truth")
        scatter!(ax_prior, t_obs, x_true_x1; color=:crimson, markersize=5)
    else
        scatter!(ax_prior, t_obs, x_true_x1; color=:crimson, markersize=5, label="true x₁")
    end
    axislegend(ax_prior)

    # ── Panel 2: analysis (posterior) marginal ───────────────────────────────
    ax_post = Axis(fig[2, 1]; xlabel="t", ylabel="x₁",
        title="Analysis step: posterior p(x₁|y₁…yₙ)$title_suffix")
    t_post_hm = isnothing(t_post) ? t_obs : t_post
    post_mat = Matrix(hcat(post_marg_history...)')
    heatmap!(ax_post, t_post_hm, x1_nodes, post_mat; colormap=:Oranges)
    ylims!(ax_post, ylo, yhi)
    if !isnothing(det_line)
        lines!(ax_post, det_line[1], det_line[2]; color=(:black, 0.6), linewidth=1.2, label="deterministic")
    end
    if !isnothing(sde_line)
        lines!(ax_post, sde_line[1], sde_line[2]; color=(:crimson, 0.8), linewidth=1.2, label="SDE truth")
        scatter!(ax_post, t_obs, x_true_x1; color=:crimson, markersize=5)
    else
        scatter!(ax_post, t_obs, x_true_x1; color=:crimson, markersize=5, label="true x₁")
    end
    axislegend(ax_post)

    isnothing(outpath) || save(outpath, fig)
    return fig
end

"""
    plot_da_snapshots(x1_nodes, marg_prior0, snap_prior, snap_post,
                      snap_true, snap_yobs, snap_t, snap_idx; σ_obs=0.05, outpath=nothing)
    -> Figure

Density-curve snapshots of the Bayesian DA cycle at selected observation times.
One column per snapshot; each panel shows:

  - light grey filled band : initial prior p(x₁)
  - blue line              : prediction p(x₁ | y₁…yₙ₋₁) before obs n
  - purple line            : observation likelihood L(x₁) = N(yₙ, σ_obs²), scaled to plot
  - orange line            : filter posterior p(x₁ | y₁…yₙ) = prediction × likelihood
  - black dashed vertical  : true x₁(tₙ)
  - grey dotted vertical   : noisy observation yₙ
"""
function plot_da_snapshots(x1_nodes, marg_prior0, snap_prior, snap_post,
    snap_true, snap_yobs, snap_t, snap_idx;
    σ_obs=0.05, outpath=nothing)
    n_snap = length(snap_idx)
    ncols = 2
    nrows = cld(n_snap, ncols)
    fig = Figure(; size=(320 * ncols, 320 * nrows), fontsize=FONT_SIZE)

    xlo, xhi = x1_nodes[1], x1_nodes[end]

    for col in 1:n_snap
        row = (col - 1) ÷ ncols + 1
        c = (col - 1) % ncols + 1
        n = snap_idx[col]
        ax = Axis(fig[row, c];
            xlabel="x₁",
            ylabel=c == 1 ? "p(x₁)" : "",
            title="obs n=$n  (t=$(round(snap_t[col], digits=1)))",
            yticklabelsvisible=c == 1)

        xlims!(ax, xlo, xhi)

        is_first = col == 1

        # ── Observation distribution N(yₙ, σ_obs²), scaled to prediction peak
        obs_dist = exp.(.-0.5 .* ((x1_nodes .- snap_yobs[col]) ./ σ_obs) .^ 2)
        obs_dist .*= maximum(snap_prior[col]) / maximum(obs_dist)

        # ── Initial prior (grey background band) ────────────────────────────
        # band!(ax, x1_nodes, zeros(length(x1_nodes)), marg_prior0;
        #     color=(:grey, 0.15))
        # lines!(ax, x1_nodes, marg_prior0;
        #     color=(:grey, 0.5), linewidth=1.0,
        #     label=is_first ? "initial prior" : nothing)

        # ── Prediction (prior before this obs) ──────────────────────────────
        lines!(ax, x1_nodes, snap_prior[col];
            color=:royalblue, linewidth=2.0,
            label=is_first ? "prediction" : nothing)

        # ── Observation distribution ─────────────────────────────────────────
        band!(ax, x1_nodes, zeros(length(x1_nodes)), obs_dist;
            color=(:dimgrey, 0.2))
        lines!(ax, x1_nodes, obs_dist;
            color=(:dimgrey, 0.7), linewidth=1.5,
            label=is_first ? "observation p(y|x₁)" : nothing)

        # ── Filter posterior (after this obs) ───────────────────────────────
        lines!(ax, x1_nodes, snap_post[col];
            color=:darkorange, linewidth=2.0,
            label=is_first ? "filter posterior" : nothing)

        # ── True x₁ ─────────────────────────────────────────────────────────
        vlines!(ax, [snap_true[col]];
            color=:black, linewidth=1.5, linestyle=:dash,
            label=is_first ? "true x₁" : nothing)

        peak = maximum([maximum(snap_prior[col]), maximum(snap_post[col])])
        ylims!(ax, 0, peak * 1.15)

        is_first && axislegend(ax; position=:lt, framevisible=true, labelsize=FONT_SIZE - 1)
    end

    Label(fig[0, :]; text="Bayesian DA: prediction + observation → posterior",
        fontsize=FONT_SIZE + 1, halign=:center)

    isnothing(outpath) || save(outpath, fig)
    return fig
end

"""
    plot_reanalysis(x1_nodes, p_prior0, p_reana; x_true_0=nothing, outpath=nothing) -> Figure

Compare the initial prior and the reanalysis posterior (both as 1D x₁ marginals).
"""
function plot_reanalysis(x1_nodes, marg_prior0, marg_reana; x_true_0=nothing, outpath=nothing)
    fig = Figure(; size=(700, 500), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1]; xlabel="x₁", ylabel="p(x₁)",
        title="Reanalysis: prior vs posterior at t=0")
    lines!(ax, x1_nodes, marg_prior0; color=:royalblue, linewidth=2, label="prior")
    lines!(ax, x1_nodes, marg_reana; color=:crimson, linewidth=2, label="reanalysis posterior")
    if !isnothing(x_true_0)
        vlines!(ax, [x_true_0]; color=:black, linestyle=:dash, linewidth=1.5, label="true x₁(0)")
    end
    axislegend(ax)
    isnothing(outpath) || save(outpath, fig)
    return fig
end

"""
    plot_zscore_kde(z_post_det, z_post_sde, z_pred_det, z_pred_sde; outpath=nothing) -> Figure

KDE of z-scores comparing prediction (dynamics only) vs posterior (after assimilation)
for deterministic and SDE truth cases. Prediction KDEs (dashed) should be wider than
posterior KDEs (solid) if the filter adds information. Both should be near N(0,1)
for a well-calibrated system; displacement or broadening indicates model error.
"""
function plot_zscore_kde(z_post_det, z_post_sde, z_pred_det, z_pred_sde; outpath=nothing)
    fig = Figure(; size=(800, 500), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1]; xlabel="z-score  (true − mean) / std",
        ylabel="density", title="Z-score distributions: prediction vs posterior")

    # KDE via Gaussian kernel, Silverman's rule bandwidth
    function kde_curve(z, xs)
        n = length(z)
        h = max(1.06 * std(z) * n^(-0.2), 0.15)
        return [mean(exp.(-0.5 .* ((x .- z) ./ h) .^ 2) ./ (h * sqrt(2π))) for x in xs]
    end

    xs = range(-6, 6; length=400)

    # Prediction (dashed) — forward dynamics only, no observation at that step
    lines!(ax, xs, kde_curve(z_pred_det, xs);
        color=:royalblue, linewidth=2.0, linestyle=:dash, label="prediction — det. truth")
    lines!(ax, xs, kde_curve(z_pred_sde, xs);
        color=:crimson, linewidth=2.0, linestyle=:dash, label="prediction — SDE truth")

    # Posterior (solid) — after assimilating the observation
    lines!(ax, xs, kde_curve(z_post_det, xs);
        color=:royalblue, linewidth=2.5, label="posterior — det. truth")
    lines!(ax, xs, kde_curve(z_post_sde, xs);
        color=:crimson, linewidth=2.5, label="posterior — SDE truth")

    # Reference N(0,1)
    lines!(ax, xs, exp.(.-0.5 .* xs .^ 2) ./ sqrt(2π);
        color=(:black, 0.4), linewidth=1.5, linestyle=:dot, label="N(0,1)")

    # Rug marks (offset rows so they don't overlap)
    scatter!(ax, z_pred_det, fill(-0.01, length(z_pred_det));
        color=(:royalblue, 0.5), markersize=10, marker=:vline)
    scatter!(ax, z_pred_sde, fill(-0.02, length(z_pred_sde));
        color=(:crimson, 0.5), markersize=10, marker=:vline)
    scatter!(ax, z_post_det, fill(-0.03, length(z_post_det));
        color=:royalblue, markersize=10, marker=:vline)
    scatter!(ax, z_post_sde, fill(-0.04, length(z_post_sde));
        color=:crimson, markersize=10, marker=:vline)

    vlines!(ax, [0.0]; color=(:black, 0.2), linewidth=1)
    axislegend(ax; position=:lt)
    isnothing(outpath) || save(outpath, fig)
    return fig
end

"""
    plot_tracking_skill(t_obs, skill_det, skill_sde; outpath=nothing) -> Figure

Compare the posterior 'skill' (true-state quantile in posterior) across
deterministic vs SDE truth conditions.
"""
function plot_tracking_skill(t_obs, skill_det, skill_sde; outpath=nothing)
    fig = Figure(; size=(900, 450), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1]; xlabel="Observation time",
        ylabel="True-state posterior quantile",
        title="Tracking skill: deterministic vs SDE truth")
    scatter!(ax, t_obs, skill_det; color=:royalblue, markersize=8, label="det. truth")
    scatter!(ax, t_obs, skill_sde; color=:crimson, markersize=8, label="SDE truth")
    hlines!(ax, [0.5]; color=:black, linestyle=:dash, linewidth=1)
    axislegend(ax)
    isnothing(outpath) || save(outpath, fig)
    return fig
end

"""
    plot_phase_plane_push(snapshot_clouds, snapshot_times, det_traj, u0_push;
                          outpath=nothing) -> Figure

Phase-plane portrait of a distribution pushed forward from a single attractor point.

- `snapshot_clouds`: vector of length n_snaps, each a (3 × N_ensemble) matrix of
  ensemble positions at that snapshot time.
- `snapshot_times`: corresponding times (for panel titles).
- `det_traj`: (3 × n_long) deterministic attractor shown as grey background.
- `u0_push`: (3,) initial condition (delta-mass start), plotted as a gold star.

Produces a grid of n_snaps rows × 4 columns:
  col 1 → x₁–x₂ plane
  col 2 → x₁–x₃ plane
  col 3 → x₂–x₃ plane
  col 4 → 3D scatter coloured by x₃ (depth)
"""
function plot_phase_plane_push(snapshot_clouds, snapshot_times, det_traj, u0_push;
                               outpath=nothing)
    n_snaps = length(snapshot_clouds)
    plane_defs = [
        (1, 2, "x₁", "x₂"),
        (1, 3, "x₁", "x₃"),
        (2, 3, "x₂", "x₃"),
    ]

    fig = Figure(; size=(1400, 320 * n_snaps), fontsize=FONT_SIZE)

    # Compute per-plane axis limits from attractor so all rows share the same scale
    lims = map(plane_defs) do (ia, ib, _, _)
        lo_a = minimum(det_traj[ia, :]) - 0.3
        hi_a = maximum(det_traj[ia, :]) + 0.3
        lo_b = minimum(det_traj[ib, :]) - 0.3
        hi_b = maximum(det_traj[ib, :]) + 0.3
        (lo_a, hi_a, lo_b, hi_b)
    end

    # Global x₃ range for the depth colormap (shared across all rows)
    x3_all = vcat([cloud[3, :] for cloud in snapshot_clouds]...)
    x3_lo, x3_hi = minimum(x3_all), maximum(x3_all)

    for (row, (cloud, tval)) in enumerate(zip(snapshot_clouds, snapshot_times))
        tstr = "t = $(round(tval, digits=1))"

        # ── 2D phase-plane columns ────────────────────────────────────────────
        for (col, ((ia, ib, xl, yl), (lo_a, hi_a, lo_b, hi_b))) in
                enumerate(zip(plane_defs, lims))

            ax = Axis(fig[row, col];
                xlabel=xl, ylabel=yl,
                title=row == 1 ? "$(xl)–$(yl)  ($tstr)" : tstr,
                titlesize=FONT_SIZE)

            lines!(ax, det_traj[ia, :], det_traj[ib, :];
                color=(:grey70, 0.35), linewidth=0.6)

            scatter!(ax, cloud[ia, :], cloud[ib, :];
                color=(:steelblue, 0.35), markersize=4)

            if row == 1
                scatter!(ax, [u0_push[ia]], [u0_push[ib]];
                    color=:gold, strokecolor=:black, strokewidth=1.5,
                    markersize=12, marker=:star5)
            end

            xlims!(ax, lo_a, hi_a)
            ylims!(ax, lo_b, hi_b)
        end

        # ── 3D scatter coloured by x₃ (depth) ────────────────────────────────
        ax3 = Axis3(fig[row, 4];
            xlabel="x₁", ylabel="x₂", zlabel="x₃",
            title=row == 1 ? "3D  ($tstr)" : tstr,
            titlesize=FONT_SIZE,
            azimuth=1.3π, elevation=0.15π)

        # Deterministic attractor as thin grey wire
        lines!(ax3, det_traj[1, :], det_traj[2, :], det_traj[3, :];
            color=(:grey60, 0.25), linewidth=0.5)

        # Ensemble cloud coloured by x₃ value (depth into the plot)
        sc = scatter!(ax3, cloud[1, :], cloud[2, :], cloud[3, :];
            color=cloud[3, :], colormap=:viridis,
            colorrange=(x3_lo, x3_hi),
            markersize=4, alpha=0.5)

        if row == 1
            scatter!(ax3, [u0_push[1]], [u0_push[2]], [u0_push[3]];
                color=:gold, strokecolor=:black, strokewidth=1.5,
                markersize=12, marker=:star5)
            # Shared colorbar next to the first 3D panel only
            Colorbar(fig[1, 5], sc; label="x₃", height=Relative(0.6))
        end
    end

    Label(fig[0, :];
        text="Distribution pushed forward from attractor point (σ = stochastic)",
        fontsize=FONT_SIZE + 1, halign=:center)

    isnothing(outpath) || save(outpath, fig)
    return fig
end

# ---------------------------------------------------------------------------
# Extension: observation interval sensitivity + EnKF comparison
# ---------------------------------------------------------------------------

"""
    plot_interval_sensitivity(dt_obs_vals, tau_L,
                              grid_rmse, enkf_rmse,
                              grid_spread, enkf_spread,
                              grid_zstd, enkf_zstd;
                              outpath=nothing) -> Figure

Three-panel figure comparing grid-based Bayesian filter vs EnKF as a function
of observation interval Δt_obs (normalised by the Lyapunov time τ_L):

  - Panel 1: RMSE of posterior mean x₁ vs true x₁
  - Panel 2: Mean posterior spread (std x₁)
  - Panel 3: Std of z-scores — should be ≈1 for a calibrated filter

`grid_rmse`, `enkf_rmse`, etc. are vectors aligned with `dt_obs_vals`.
NaN entries (grid filter failed at that interval) are omitted from the plot.
"""
function plot_interval_sensitivity(
        dt_obs_vals, tau_L::Real,
        grid_rmse, enkf_rmse,
        grid_spread, enkf_spread,
        grid_zstd, enkf_zstd;
        outpath=nothing)

    x = [dt / tau_L for dt in dt_obs_vals]   # normalised observation intervals

    fig = Figure(; size=(1400, 480), fontsize=FONT_SIZE)

    panel_defs = [
        (1, "RMSE x₁",            grid_rmse,   enkf_rmse,   false),
        (2, "Posterior spread x₁", grid_spread, enkf_spread, false),
        (3, "z-score std",         grid_zstd,   enkf_zstd,   true),
    ]

    for (col, ylabel, g_y, e_y, add_ref) in panel_defs
        ax = Axis(fig[1, col];
            xlabel = "Δtobs / τL",
            ylabel = ylabel,
            xscale = log10,
            xticks = (x, ["$(round(v, sigdigits=2))" for v in x]))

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

        # Mark the Lyapunov time if the x-range reaches it
        maximum(x) >= 0.5 && vlines!(ax, [1.0];
            color=(:black, 0.25), linewidth=1, linestyle=:dot)

        axislegend(ax; position=:lt)
    end

    Label(fig[0, :];
        text="Grid-based Bayes vs EnKF: filter skill vs observation interval",
        fontsize=FONT_SIZE + 1, halign=:center)

    isnothing(outpath) || save(outpath, fig)
    return fig
end

# ---------------------------------------------------------------------------
# Extensions: bifurcation, KL divergence, predictability horizon
# ---------------------------------------------------------------------------

"""
    plot_bifurcation(kappa_prime_vals, maxima_by_kappa; κ_default=0.8544, outpath=nothing) -> Figure

Bifurcation diagram: local maxima of x₁ vs κ′ (dimensionless stiffness).
One dot per detected local maximum; reveals period-doubling route to chaos.
"""
function plot_bifurcation(kappa_prime_vals, maxima_by_kappa;
                          κ_default=0.8544, outpath=nothing)
    fig = Figure(; size=(1200, 550), fontsize=FONT_SIZE)
    ax  = Axis(fig[1, 1];
        xlabel = "κ′  (dimensionless stiffness ratio)",
        ylabel = "x₁ local maxima (log slip velocity)",
        title  = "Bifurcation diagram: period-doubling route to chaos")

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

    isnothing(outpath) || save(outpath, fig)
    return fig
end

"""
    plot_kl_divergence(t_obs, kl_vals, x_true_x1; title="", outpath=nothing) -> Figure

Two-panel figure: D_KL(posterior ‖ prediction) at each analysis step (top)
and the true x₁ trajectory (bottom). Spikes in KL coincide with stick-slip
events where the observation is most informative.
"""
function plot_kl_divergence(t_obs, kl_vals, x_true_x1;
                             title="", outpath=nothing)
    fig = Figure(; size=(1000, 580), fontsize=FONT_SIZE)
    title_sfx = isempty(title) ? "" : " — $title"

    ax_kl = Axis(fig[1, 1];
        xlabel = "Observation time  t",
        ylabel = "D_KL(post ‖ prior)",
        title  = "Information gain per observation$title_sfx")
    lines!(ax_kl,  t_obs, kl_vals; color=(:royalblue, 0.5), linewidth=1.5)
    scatter!(ax_kl, t_obs, kl_vals; color=:royalblue, markersize=8)

    ax_x1 = Axis(fig[2, 1];
        xlabel = "Observation time  t",
        ylabel = "true x₁",
        title  = "True log slip velocity (stick-slip events appear as spikes)")
    lines!(ax_x1,   t_obs, x_true_x1; color=:crimson, linewidth=1.5)
    scatter!(ax_x1, t_obs, x_true_x1; color=:crimson, markersize=6)

    isnothing(outpath) || save(outpath, fig)
    return fig
end

"""
    plot_predictability(t_vals, entropy_vals, lambda1, H_climate; outpath=nothing) -> Figure

Differential entropy H(t) of a pushed-forward localised distribution vs forecast lead time.
Overlays the theoretical Lyapunov growth line and the climate (attractor) entropy.
The intersection defines the predictability horizon.
"""
function plot_predictability(t_vals, entropy_vals, lambda1, H_climate;
                              outpath=nothing)
    fig = Figure(; size=(900, 520), fontsize=FONT_SIZE)
    ax  = Axis(fig[1, 1];
        xlabel = "Forecast lead time  t",
        ylabel = "Differential entropy  H(t)",
        title  = "Predictability horizon: entropy growth vs Lyapunov rate")

    lines!(ax, t_vals, entropy_vals;
        color=:royalblue, linewidth=2.5, label="H(t)  (grid push-forward)")

    H0       = entropy_vals[1]
    t_theory = range(t_vals[1], t_vals[end]; length=300)
    lines!(ax, t_theory, H0 .+ lambda1 .* (t_theory .- t_vals[1]);
        color=(:crimson, 0.75), linewidth=1.8, linestyle=:dash,
        label="H(0) + λ₁ t  (Lyapunov growth)")

    hlines!(ax, [H_climate];
        color=(:black, 0.55), linewidth=1.5, linestyle=:dot,
        label="Attractor entropy H_∞")

    axislegend(ax; position=:lt)
    isnothing(outpath) || save(outpath, fig)
    return fig
end
