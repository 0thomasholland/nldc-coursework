# ---------------------------------------------------------------------------
# Sections 3 & 4: Bayesian assimilation plots
# ---------------------------------------------------------------------------

# Compute posterior mean and std from a vector of marginal PDFs over x1_nodes.
function _marg_moments(marg_history, x1_nodes)
    dx1 = length(x1_nodes) > 1 ? x1_nodes[2] - x1_nodes[1] : 1.0
    mus  = [sum(x1_nodes .* m) * dx1 for m in marg_history]
    sigs = [sqrt(max(sum((x1_nodes .- mu).^2 .* m) * dx1, 0.0))
            for (mu, m) in zip(mus, marg_history)]
    return mus, sigs
end

"""
    plot_assimilation(t_obs, post_marg_history, smoother_marg_history,
                      x1_nodes, y_obs; ...) -> Figure

Two-panel figure showing the Bayesian DA cycle on the x₁ marginal:
  - Top: filter posterior heatmap over time
  - Bottom: smoother posterior heatmap over time
Both overlay the true trajectory and the noisy observations (dots).
"""
function plot_assimilation(t_obs, post_marg_history, smoother_marg_history,
    x1_nodes, y_obs; title="", t_prior=nothing, t_post=nothing,
    det_line=nothing, sde_line=nothing, outpath=nothing,
    truth_color=COLOR_SDE, truth_label="SDE truth",
    shared_ylims=nothing)
    n_obs = length(t_obs)
    fig = Figure(; size=(PDF_FULL, round(Int, PDF_FULL * 2/3)), fontsize=FONT_SIZE)

    # Use shared y-limits if provided, otherwise compute from probability mass
    if !isnothing(shared_ylims)
        ylo, yhi = shared_ylims
    else
        all_mass = vec(sum(hcat(post_marg_history..., smoother_marg_history...), dims=2))
        threshold = 0.005 * maximum(all_mass)
        active = x1_nodes[all_mass.>threshold]
        if isempty(active)
            ylo, yhi = x1_nodes[1], x1_nodes[end]
        else
            pad = max(0.3 * (active[end] - active[1]), 0.3)
            ylo = active[1] - pad
            yhi = active[end] + pad
        end
    end

    det_label = isnothing(sde_line) ? truth_label : "deterministic reference"
    title_suffix = isempty(title) ? "" : " — $title"

    # ── Panel 1: filter posterior marginal ─────────────────────────────────
    ax_prior = Axis(fig[1, 1]; xlabel="t (t.u.)", ylabel="x₁",
        title="Filter posterior p(x₁|y₁…yₜ)$title_suffix",
        xautolimitmargin=(0, 0))
    t_prior_hm = isnothing(t_prior) ? t_obs : t_prior
    prior_mat = Matrix(hcat(post_marg_history...)')
    hm_prior = heatmap!(ax_prior, t_prior_hm, x1_nodes, prior_mat; colormap=COLORMAP_ASSIM, interpolate=true)
    ylims!(ax_prior, ylo, yhi)
    if !isnothing(det_line)
        lines!(ax_prior, det_line[1], det_line[2]; color=(:black, 0.6), linewidth=1.2, label=det_label)
    end
    if !isnothing(sde_line)
        lines!(ax_prior, sde_line[1], sde_line[2]; color=(truth_color, 0.8), linewidth=1.2, label=truth_label)
    end
    scatter!(ax_prior, t_obs, y_obs; color=truth_color, markersize=5, label="observations")

    # ── Panel 2: smoother posterior marginal ───────────────────────────────
    ax_post = Axis(fig[2, 1]; xlabel="t (t.u.)", ylabel="x₁",
        title="Smoother (backward from end)$title_suffix",
        xautolimitmargin=(0, 0))
    t_post_hm = isnothing(t_post) ? t_obs : t_post
    post_mat = Matrix(hcat(smoother_marg_history...)')
    hm_post = heatmap!(ax_post, t_post_hm, x1_nodes, post_mat; colormap=COLORMAP_ASSIM, interpolate=true)
    ylims!(ax_post, ylo, yhi)
    if !isnothing(det_line)
        lines!(ax_post, det_line[1], det_line[2]; color=(:black, 0.6), linewidth=1.2, label=det_label)
    end
    if !isnothing(sde_line)
        lines!(ax_post, sde_line[1], sde_line[2]; color=(truth_color, 0.8), linewidth=1.2, label=truth_label)
    end
    scatter!(ax_post, t_obs, y_obs; color=truth_color, markersize=5, label="observations")

    Colorbar(fig[1, 2], hm_prior; label="density", width=8)
    Colorbar(fig[2, 2], hm_post; label="density", width=8)

    Legend(fig[3, 1], ax_prior; orientation=:horizontal, framevisible=true,
        tellwidth=false, tellheight=true)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_assimilation_lines(t_obs, post_marg_history, smoother_marg_history,
                            x1_nodes, y_obs; ...) -> Figure

Same layout as plot_assimilation but replaces heatmaps with posterior mean ± std lines,
computed from the marginal PDFs.
"""
function plot_assimilation_lines(t_obs, post_marg_history, smoother_marg_history,
    x1_nodes, y_obs; title="", t_prior=nothing, t_post=nothing,
    det_line=nothing, sde_line=nothing, outpath=nothing,
    truth_color=COLOR_SDE, truth_label="SDE truth",
    shared_ylims=nothing)

    fig = Figure(; size=(PDF_FULL, round(Int, PDF_FULL * 2/3)), fontsize=FONT_SIZE)
    det_label = isnothing(sde_line) ? truth_label : "deterministic reference"
    title_suffix = isempty(title) ? "" : " — $title"

    t_prior_hm = isnothing(t_prior) ? t_obs : t_prior
    t_post_hm  = isnothing(t_post)  ? t_obs : t_post

    mus_f, sigs_f = _marg_moments(post_marg_history,     x1_nodes)
    mus_s, sigs_s = _marg_moments(smoother_marg_history, x1_nodes)

    # shared y-limits
    if !isnothing(shared_ylims)
        ylo, yhi = shared_ylims
    else
        all_mu  = vcat(mus_f, mus_s)
        all_sig = vcat(sigs_f, sigs_s)
        pad = 0.5
        ylo = minimum(all_mu .- all_sig) - pad
        yhi = maximum(all_mu .+ all_sig) + pad
    end

    ax_ref = nothing
    for (panel, t_hm, mus, sigs, panel_title) in (
            (1, t_prior_hm, mus_f, sigs_f, "Filter posterior mean ± std x₁$title_suffix"),
            (2, t_post_hm,  mus_s, sigs_s, "Smoother mean ± std x₁$title_suffix"))
        ax = Axis(fig[panel, 1]; xlabel="t (t.u.)", ylabel="x₁", title=panel_title,
                  xautolimitmargin=(0, 0))
        band!(ax, t_hm, mus .- sigs, mus .+ sigs; color=(truth_color, 0.2))
        lines!(ax, t_hm, mus; color=truth_color, linewidth=2.0, label="post. mean")
        if !isnothing(det_line)
            lines!(ax, det_line[1], det_line[2]; color=(:black, 0.6), linewidth=1.2, label=det_label)
        end
        if !isnothing(sde_line)
            lines!(ax, sde_line[1], sde_line[2]; color=(truth_color, 0.5), linewidth=1.2,
                   linestyle=:dash, label=truth_label)
        end
        scatter!(ax, t_obs, y_obs; color=truth_color, markersize=5, label="observations")
        ylims!(ax, ylo, yhi)
        isnothing(ax_ref) && (ax_ref = ax)
    end

    !isnothing(ax_ref) && Legend(fig[3, 1], ax_ref; orientation=:horizontal,
        framevisible=true, tellwidth=false, tellheight=true)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_assimilation_x123(t_obs,
        post_marg_x1_dense, smoother_marg_x1,
        post_marg_x2_dense, smoother_marg_x2,
        post_marg_x3_dense, smoother_marg_x3,
        x1_nodes, x2_nodes, x3_nodes, y_obs; ...) -> Figure

Six-panel heatmap figure (3 rows × 2 cols) showing the Bayesian DA cycle on all
three marginals inferred from x₁ observations:
  - Rows: x₁, x₂, x₃ marginals
  - Cols: Filter posterior | Smoother posterior
Each panel has its own colour scale. The x₁ row overlays the true trajectory and the
noisy observations (dots); x₂ and x₃ are not observed.
"""
function plot_assimilation_x123(t_obs,
    post_marg_x1_dense, smoother_marg_x1,
    post_marg_x2_dense, smoother_marg_x2,
    post_marg_x3_dense, smoother_marg_x3,
    x1_nodes, x2_nodes, x3_nodes, y_obs;
    title="", t_prior=nothing, t_post=nothing,
    det_line=nothing, sde_line=nothing, outpath=nothing,
    truth_color=COLOR_SDE, truth_label="SDE truth",
    shared_ylims_x1=nothing)

    n_obs = length(t_obs)
    fig = Figure(; size=(PDF_FULL, round(Int, PDF_FULL * 1.4)), fontsize=FONT_SIZE)
    det_label = isnothing(sde_line) ? truth_label : "deterministic reference"
    title_suffix = isempty(title) ? "" : " — $title"

    t_f = isnothing(t_prior) ? t_obs : t_prior
    t_s = isnothing(t_post)  ? t_obs : t_post

    vars = (
        (1, "x₁", x1_nodes, post_marg_x1_dense, smoother_marg_x1, shared_ylims_x1),
        (2, "x₂", x2_nodes, post_marg_x2_dense, smoother_marg_x2, nothing),
        (3, "x₃", x3_nodes, post_marg_x3_dense, smoother_marg_x3, nothing),
    )

    ax_ref = nothing
    for (row, varname, nodes, filt_marg, smooth_marg, ylims_hint) in vars
        # Compute y-limits from probability mass
        if !isnothing(ylims_hint)
            ylo, yhi = ylims_hint
        else
            all_mass = vec(sum(hcat(filt_marg..., smooth_marg...), dims=2))
            threshold = 0.005 * maximum(all_mass)
            active = nodes[all_mass .> threshold]
            if isempty(active)
                ylo, yhi = nodes[1], nodes[end]
            else
                pad = max(0.3 * (active[end] - active[1]), 0.3)
                ylo = active[1] - pad
                yhi = active[end] + pad
            end
        end

        for (col, t_hm, marg_hist, panel_label) in (
                (1, t_f, filt_marg,   "Filter p($varname|y₁…yₜ)$title_suffix"),
                (2, t_s, smooth_marg, "Smoother p($varname)$title_suffix"))
            ax = Axis(fig[row, 2col - 1]; xlabel="t (t.u.)", ylabel=varname,
                title=panel_label, xautolimitmargin=(0, 0))
            mat = Matrix(hcat(marg_hist...)')
            hm = heatmap!(ax, t_hm, nodes, mat; colormap=COLORMAP_ASSIM, interpolate=true)
            ylims!(ax, ylo, yhi)
            if row == 1 && !isnothing(det_line)
                lines!(ax, det_line[1], det_line[2]; color=(:black, 0.6), linewidth=1.2, label=det_label)
            end
            if row == 1 && !isnothing(sde_line)
                lines!(ax, sde_line[1], sde_line[2]; color=(truth_color, 0.8), linewidth=1.2, label=truth_label)
            end
            row == 1 && scatter!(ax, t_obs, y_obs; color=truth_color, markersize=5, label="observations")
            Colorbar(fig[row, 2col], hm; label="density", width=6)
            if row == 1 && col == 1
                ax_ref = ax
            end
        end
    end

    if !isnothing(ax_ref)
        Legend(fig[4, 1:4], ax_ref; orientation=:horizontal, framevisible=true,
            tellwidth=false, tellheight=true)
    end

    colgap!(fig.layout, 1, 4)
    colgap!(fig.layout, 3, 4)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_assimilation_lines_x123(t_obs,
        post_marg_x1_dense, smoother_marg_x1,
        post_marg_x2_dense, smoother_marg_x2,
        post_marg_x3_dense, smoother_marg_x3,
        x1_nodes, x2_nodes, x3_nodes, x_true_obs, y_obs; ...) -> Figure

Six-panel mean ± std figure (3 rows × 2 cols) showing inferred x₁, x₂, x₃
from x₁-only observations (dots, x₁ row only; `x_true_obs` only sets the y-limits):
  - Rows: x₁, x₂, x₃ marginals
  - Cols: Filter posterior | Smoother posterior
"""
function plot_assimilation_lines_x123(t_obs,
    post_marg_x1_dense, smoother_marg_x1,
    post_marg_x2_dense, smoother_marg_x2,
    post_marg_x3_dense, smoother_marg_x3,
    x1_nodes, x2_nodes, x3_nodes, x_true_obs, y_obs;
    title="", t_prior=nothing, t_post=nothing,
    det_line=nothing, sde_line=nothing, outpath=nothing,
    truth_color=COLOR_SDE, truth_label="SDE truth",
    shared_ylims_x1=nothing)

    fig = Figure(; size=(PDF_FULL, round(Int, PDF_FULL * 1.4)), fontsize=FONT_SIZE)
    det_label = isnothing(sde_line) ? truth_label : "deterministic reference"
    title_suffix = isempty(title) ? "" : " — $title"

    t_f = isnothing(t_prior) ? t_obs : t_prior
    t_s = isnothing(t_post)  ? t_obs : t_post

    vars = (
        (1, "x₁", x1_nodes, post_marg_x1_dense, smoother_marg_x1, 1, shared_ylims_x1),
        (2, "x₂", x2_nodes, post_marg_x2_dense, smoother_marg_x2, 2, nothing),
        (3, "x₃", x3_nodes, post_marg_x3_dense, smoother_marg_x3, 3, nothing),
    )

    ax_ref = nothing
    for (row, varname, nodes, filt_marg, smooth_marg, obs_row, ylims_hint) in vars
        mus_f, sigs_f = _marg_moments(filt_marg,   nodes)
        mus_s, sigs_s = _marg_moments(smooth_marg, nodes)

        if !isnothing(ylims_hint)
            ylo, yhi = ylims_hint
        else
            all_mu  = vcat(mus_f, mus_s)
            all_sig = vcat(sigs_f, sigs_s)
            true_vals = x_true_obs[obs_row, :]
            pad = 0.5
            ylo = min(minimum(all_mu .- all_sig), minimum(true_vals)) - pad
            yhi = max(maximum(all_mu .+ all_sig), maximum(true_vals)) + pad
        end

        for (col, t_hm, mus, sigs, panel_label) in (
                (1, t_f, mus_f, sigs_f, "Filter mean ± std $varname$title_suffix"),
                (2, t_s, mus_s, sigs_s, "Smoother mean ± std $varname$title_suffix"))
            ax = Axis(fig[row, col]; xlabel="t (t.u.)", ylabel=varname,
                title=panel_label, xautolimitmargin=(0, 0))
            band!(ax, t_hm, mus .- sigs, mus .+ sigs; color=(truth_color, 0.2))
            lines!(ax, t_hm, mus; color=truth_color, linewidth=2.0, label="post. mean")
            if row == 1 && !isnothing(det_line)
                lines!(ax, det_line[1], det_line[2]; color=(:black, 0.6), linewidth=1.2, label=det_label)
            end
            if row == 1 && !isnothing(sde_line)
                lines!(ax, sde_line[1], sde_line[2]; color=(truth_color, 0.5), linewidth=1.2,
                    linestyle=:dash, label=truth_label)
            end
            row == 1 && scatter!(ax, t_obs, y_obs; color=truth_color, markersize=5, label="observations")
            ylims!(ax, ylo, yhi)
            if isnothing(ax_ref)
                ax_ref = ax
            end
        end
    end

    if !isnothing(ax_ref)
        Legend(fig[4, 1:2], ax_ref; orientation=:horizontal, framevisible=true,
            tellwidth=false, tellheight=true)
    end

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_da_snapshots(x1_nodes, marg_prior0, snap_prior, snap_post,
                      snap_true, snap_yobs, snap_t, snap_idx; σ_obs=0.05, outpath=nothing)
    -> Figure

Density-curve snapshots of the Bayesian DA cycle at selected observation times.
"""
function plot_da_snapshots(x1_nodes, marg_prior0, snap_prior, snap_post,
    snap_true, snap_yobs, snap_t, snap_idx;
    σ_obs=0.05, outpath=nothing)
    n_snap = length(snap_idx)
    ncols = 2
    nrows = cld(n_snap, ncols)
    cell = round(Int, PDF_HALF / ncols)
    fig = Figure(; size=(PDF_HALF, cell * nrows), fontsize=FONT_SIZE)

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

        # Observation distribution N(yₙ, σ_obs²), scaled to prediction peak
        obs_dist = exp.(.-0.5 .* ((x1_nodes .- snap_yobs[col]) ./ σ_obs) .^ 2)
        obs_dist .*= maximum(snap_prior[col]) / maximum(obs_dist)

        # Prediction (prior before this obs)
        lines!(ax, x1_nodes, snap_prior[col];
            color=COLOR_PRIOR, linewidth=2.0,
            label=is_first ? "prediction" : nothing)

        # Observation distribution
        band!(ax, x1_nodes, zeros(length(x1_nodes)), obs_dist;
            color=(COLOR_OBS, 0.2))
        lines!(ax, x1_nodes, obs_dist;
            color=(COLOR_OBS, 0.7), linewidth=1.5,
            label=is_first ? "observation p(y|x₁)" : nothing)

        # Filter posterior (after this obs)
        lines!(ax, x1_nodes, snap_post[col];
            color=COLOR_POSTERIOR, linewidth=2.0,
            label=is_first ? "filter posterior" : nothing)

        # True x₁
        vlines!(ax, [snap_true[col]];
            color=:black, linewidth=1.5, linestyle=:dash,
            label=is_first ? "true x₁" : nothing)

        peak = maximum([maximum(snap_prior[col]), maximum(snap_post[col])])
        ylims!(ax, 0, peak * 1.15)

        is_first && axislegend(ax; position=:lt, framevisible=true, labelsize=FONT_SIZE - 1)
    end

    Label(fig[0, :]; text="Bayesian DA: prediction + observation → posterior",
        fontsize=FONT_SIZE + 1, halign=:center)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_reanalysis(x1_nodes, marg_prior0, marg_reana; x_true_0=nothing, outpath=nothing) -> Figure

Compare the initial prior and the reanalysis posterior (both as 1D x₁ marginals).
"""
function plot_reanalysis(x1_nodes, marg_prior0, marg_reana; x_true_0=nothing, outpath=nothing)
    fig = Figure(; size=(PDF_HALF, round(Int, PDF_HALF * 500/700)), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1]; xlabel="x₁", ylabel="p(x₁)",
        title="Reanalysis: prior vs posterior at t=0")
    lines!(ax, x1_nodes, marg_prior0; color=COLOR_PRIOR, linewidth=2, label="prior")
    lines!(ax, x1_nodes, marg_reana; color=COLOR_POSTERIOR, linewidth=2, label="reanalysis posterior")
    if !isnothing(x_true_0)
        vlines!(ax, [x_true_0]; color=:black, linestyle=:dash, linewidth=1.5, label="true x₁(0)")
    end
    axislegend(ax)
    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_zscore_kde(z_post_det, z_post_sde, z_smooth_det, z_smooth_sde;
                    z_post_sde_x23=nothing, z_smooth_sde_x23=nothing, outpath=nothing) -> Figure

KDE of z-scores comparing filter vs smoother for deterministic and SDE truth.
"""
function plot_zscore_kde(z_post_det, z_post_sde, z_smooth_det, z_smooth_sde;
    z_post_sde_x23=nothing, z_smooth_sde_x23=nothing, outpath=nothing)
    fig = Figure(; size=(PDF_HALF, round(Int, PDF_HALF * 500/800)), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1]; xlabel="z-score  (true − mean) / std",
        ylabel="density", title="Z-score distributions: filter vs smoother")

    # KDE via Gaussian kernel, Silverman's rule bandwidth
    function kde_curve(z, xs)
        n = length(z)
        iqr = quantile(z, 0.75) - quantile(z, 0.25)
        sigma = min(std(z), iqr / 1.34)
        h = max(1.06 * sigma * n^(-0.2), 0.15)
        return [mean(exp.(-0.5 .* ((x .- z) ./ h) .^ 2) ./ (h * sqrt(2π))) for x in xs]
    end

    xs = range(-6, 6; length=400)

    # Smoother (dashed)
    lines!(ax, xs, kde_curve(z_smooth_det, xs);
        color=COLOR_ODE, linewidth=2.0, linestyle=:dash, label="smoother — det. truth")
    lines!(ax, xs, kde_curve(z_smooth_sde, xs);
        color=COLOR_SDE, linewidth=2.0, linestyle=:dash, label="smoother — SDE(x₁) truth")
    if !isnothing(z_smooth_sde_x23)
        lines!(ax, xs, kde_curve(z_smooth_sde_x23, xs);
            color=COLOR_SDE_X23, linewidth=2.0, linestyle=:dash, label="smoother — SDE(x₂x₃) truth")
    end

    # Posterior (solid)
    lines!(ax, xs, kde_curve(z_post_det, xs);
        color=COLOR_ODE, linewidth=2.5, label="posterior — det. truth")
    lines!(ax, xs, kde_curve(z_post_sde, xs);
        color=COLOR_SDE, linewidth=2.5, label="posterior — SDE(x₁) truth")
    if !isnothing(z_post_sde_x23)
        lines!(ax, xs, kde_curve(z_post_sde_x23, xs);
            color=COLOR_SDE_X23, linewidth=2.5, label="posterior — SDE(x₂x₃) truth")
    end

    # Reference N(0,1)
    lines!(ax, xs, exp.(.-0.5 .* xs .^ 2) ./ sqrt(2π);
        color=(:black, 0.4), linewidth=1.5, linestyle=:dot, label="N(0,1)")

    vlines!(ax, [0.0]; color=(:black, 0.2), linewidth=1)
    axislegend(ax; position=:lt)
    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_zscore_kde_facet(z_post_det, z_post_sde, z_smooth_det, z_smooth_sde;
                          z_post_sde_x23=nothing, z_smooth_sde_x23=nothing, outpath=nothing) -> Figure

Facet KDE plot: 3 cols (det / SDE(x₁) / SDE(x₂x₃) truth) × 2 rows (filter | smoother).
Each panel shows the z-score KDE and N(0,1) reference. No legends. Shared x-axis.
Bandwidth: 0.9 min(σ̂, IQR/1.34) n^(-1/5).
"""
function plot_zscore_kde_facet(z_post_det, z_post_sde, z_smooth_det, z_smooth_sde;
    z_post_sde_x23=nothing, z_smooth_sde_x23=nothing, outpath=nothing)

    function kde_curve(z, xs)
        n = length(z)
        iqr = quantile(z, 0.75) - quantile(z, 0.25)
        sigma = min(std(z), iqr / 1.34)
        h = 0.9 * sigma * n^(-0.2)
        return [mean(exp.(-0.5 .* ((x .- z) ./ h) .^ 2) ./ (h * sqrt(2π))) for x in xs]
    end

    n_cols = isnothing(z_post_sde_x23) ? 2 : 3
    xs = range(-6, 6; length=400)
    normal_ref = exp.(.-0.5 .* xs .^ 2) ./ sqrt(2π)

    cols_data = [
        (z_post_det,     z_smooth_det,     COLOR_ODE,     "det. truth"),
        (z_post_sde,     z_smooth_sde,     COLOR_SDE,     "SDE(x₁) truth"),
    ]
    if !isnothing(z_post_sde_x23)
        push!(cols_data, (z_post_sde_x23, z_smooth_sde_x23, COLOR_SDE_X23, "SDE(x₂x₃) truth"))
    end

    fig = Figure(; size=(PDF_FULL, round(Int, PDF_FULL * 0.64)), fontsize=FONT_SIZE)

    all_axes = Axis[]
    for (colidx, (z_filt, z_smooth, col, label)) in enumerate(cols_data)
        for (rowidx, (z, side)) in enumerate([(z_filt, "Filter"), (z_smooth, "Smoother")])
            is_bottom = rowidx == 2
            ax = Axis(fig[rowidx, colidx];
                title="$side — $label",
                xlabel=is_bottom ? "z-score" : "",
                xticks=LinearTicks(5))
            hideydecorations!(ax; grid=false)
            if !is_bottom
                hidexdecorations!(ax; grid=false, ticks=false, ticklabels=true)
            end
            lines!(ax, xs, kde_curve(z, xs); color=col, linewidth=2.0)
            lines!(ax, xs, normal_ref; color=(:black, 0.4), linewidth=1.5, linestyle=:dot)
            vlines!(ax, [0.0]; color=(:black, 0.2), linewidth=1)
            push!(all_axes, ax)
        end
    end

    linkxaxes!(all_axes...)
    xlims!(all_axes[1], -6, 6)
    colgap!(fig.layout, 8)
    rowgap!(fig.layout, 6)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_zscore_skill_facet(z_post_det, z_post_sde, z_smooth_det, z_smooth_sde,
                            skill_det, skill_sde, skill_smooth_det, skill_smooth_sde; ...) -> Figure

Extended facet: 3 cols (det / SDE(x₁) / SDE(x₂x₃)) × 4 rows (filter KDE | smoother KDE | filter skill | smoother skill).
Bottom rows show posterior quantile histograms with uniform reference line.
"""
function plot_zscore_skill_facet(z_post_det, z_post_sde, z_smooth_det, z_smooth_sde,
    skill_det, skill_sde, skill_smooth_det, skill_smooth_sde;
    z_post_sde_x23=nothing, z_smooth_sde_x23=nothing, skill_sde_x23=nothing, skill_smooth_sde_x23=nothing, outpath=nothing)

    function kde_curve(z, xs)
        n = length(z)
        iqr = quantile(z, 0.75) - quantile(z, 0.25)
        sigma = min(std(z), iqr / 1.34)
        h = max(1.06 * sigma * n^(-0.2), 0.15)
        return [mean(exp.(-0.5 .* ((x .- z) ./ h) .^ 2) ./ (h * sqrt(2π))) for x in xs]
    end

    n_cols = isnothing(z_post_sde_x23) ? 2 : 3
    xs = range(-6, 6; length=400)
    normal_ref = exp.(.-0.5 .* xs .^ 2) ./ sqrt(2π)
    skill_edges = 0:0.1:1

    cols_data = [
        (z_post_det,    z_smooth_det,    skill_det,    skill_smooth_det,    COLOR_ODE,     "det. truth"),
        (z_post_sde,    z_smooth_sde,    skill_sde,    skill_smooth_sde,    COLOR_SDE,     "SDE(x₁) truth"),
    ]
    if !isnothing(z_post_sde_x23)
        push!(cols_data, (z_post_sde_x23, z_smooth_sde_x23, skill_sde_x23, skill_smooth_sde_x23, COLOR_SDE_X23, "SDE(x₂x₃) truth"))
    end

    fig = Figure(; size=(PDF_FULL, round(Int, PDF_FULL * 1.2)), fontsize=FONT_SIZE)

    all_kde_axes = Axis[]
    for (colidx, (z_filt, z_smooth, skill, skill_smooth, col, label)) in enumerate(cols_data)
        # Row 1: filter KDE
        ax1 = Axis(fig[1, colidx]; title="Filter — $label", xticks=LinearTicks(5))
        hideydecorations!(ax1; grid=false)
        hidexdecorations!(ax1; grid=false, ticks=false, ticklabels=true)
        lines!(ax1, xs, kde_curve(z_filt, xs); color=col, linewidth=2.0)
        lines!(ax1, xs, normal_ref; color=(:black, 0.4), linewidth=1.5, linestyle=:dot)
        vlines!(ax1, [0.0]; color=(:black, 0.2), linewidth=1)
        push!(all_kde_axes, ax1)

        # Row 2: smoother KDE
        ax2 = Axis(fig[2, colidx]; title="Smoother — $label", xticks=LinearTicks(5))
        hideydecorations!(ax2; grid=false)
        hidexdecorations!(ax2; grid=false, ticks=false, ticklabels=true)
        lines!(ax2, xs, kde_curve(z_smooth, xs); color=col, linewidth=2.0)
        lines!(ax2, xs, normal_ref; color=(:black, 0.4), linewidth=1.5, linestyle=:dot)
        vlines!(ax2, [0.0]; color=(:black, 0.2), linewidth=1)
        push!(all_kde_axes, ax2)

        # Row 3: filter skill histogram
        n_obs = length(skill)
        expected = n_obs / 10
        ax3 = Axis(fig[3, colidx];
            xlabel="posterior quantile", ylabel=colidx == 1 ? "Count" : "",
            title="PIT (Filter) — $label")
        hideydecorations!(ax3; grid=false, label=colidx != 1, ticklabels=colidx != 1, ticks=colidx != 1)
        hist!(ax3, skill; bins=skill_edges, color=(col, 0.6))
        hlines!(ax3, [expected]; color=:black, linewidth=1.5, linestyle=:dash)
        xlims!(ax3, 0, 1)

        # Row 4: smoother skill histogram
        ax4 = Axis(fig[4, colidx];
            xlabel="posterior quantile", ylabel=colidx == 1 ? "Count" : "",
            title="PIT (Smoother) — $label")
        hideydecorations!(ax4; grid=false, label=colidx != 1, ticklabels=colidx != 1, ticks=colidx != 1)
        if !isnothing(skill_smooth)
            n_obs_smooth = length(skill_smooth)
            expected_smooth = n_obs_smooth / 10
            hist!(ax4, skill_smooth; bins=skill_edges, color=(col, 0.6))
            hlines!(ax4, [expected_smooth]; color=:black, linewidth=1.5, linestyle=:dash)
        end
        xlims!(ax4, 0, 1)
    end

    linkxaxes!(all_kde_axes...)
    xlims!(all_kde_axes[1], -6, 6)
    Label(fig[1:2, 0], "density"; rotation=π/2, tellheight=false)
    colgap!(fig.layout, 8)
    rowgap!(fig.layout, 8)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_zscore_sq_kde(z_post_det, z_post_sde, z_smooth_det, z_smooth_sde;
                       z_post_sde_x23=nothing, z_smooth_sde_x23=nothing, outpath=nothing) -> Figure

KDE of squared z-scores comparing filter vs smoother for deterministic and SDE truth.
"""
function plot_zscore_sq_kde(z_post_det, z_post_sde, z_smooth_det, z_smooth_sde;
    z_post_sde_x23=nothing, z_smooth_sde_x23=nothing, outpath=nothing)
    fig = Figure(; size=(PDF_HALF, round(Int, PDF_HALF * 500/800)), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1]; xlabel="squared z-score",
        ylabel="density", title="Squared Z-score distributions: filter vs smoother")

    function kde_curve(z, xs)
        z2 = z .^ 2
        n = length(z2)
        iqr = quantile(z2, 0.75) - quantile(z2, 0.25)
        sigma = min(std(z2), iqr / 1.34)
        h = max(1.06 * sigma * n^(-0.2), 0.15)
        return [mean(exp.(-0.5 .* ((x .- z2) ./ h) .^ 2) ./ (h * sqrt(2π))) for x in xs]
    end

    xs = range(0, 15; length=400)

    lines!(ax, xs, kde_curve(z_smooth_det, xs);
        color=COLOR_ODE, linewidth=2.0, linestyle=:dash, label="smoother — det. truth")
    lines!(ax, xs, kde_curve(z_smooth_sde, xs);
        color=COLOR_SDE, linewidth=2.0, linestyle=:dash, label="smoother — SDE(x₁) truth")
    if !isnothing(z_smooth_sde_x23)
        lines!(ax, xs, kde_curve(z_smooth_sde_x23, xs);
            color=COLOR_SDE_X23, linewidth=2.0, linestyle=:dash, label="smoother — SDE(x₂x₃) truth")
    end

    lines!(ax, xs, kde_curve(z_post_det, xs);
        color=COLOR_ODE, linewidth=2.5, label="posterior — det. truth")
    lines!(ax, xs, kde_curve(z_post_sde, xs);
        color=COLOR_SDE, linewidth=2.5, label="posterior — SDE(x₁) truth")
    if !isnothing(z_post_sde_x23)
        lines!(ax, xs, kde_curve(z_post_sde_x23, xs);
            color=COLOR_SDE_X23, linewidth=2.5, label="posterior — SDE(x₂x₃) truth")
    end

    chi_sq_pdf = map(x -> x <= 0 ? 0.0 : (1.0 / sqrt(2π * x)) * exp(-x / 2.0), xs)
    lines!(ax, xs, chi_sq_pdf;
        color=(:black, 0.4), linewidth=1.5, linestyle=:dot, label="χ²(1)")

    ylims!(ax, 0, 0.8)
    xlims!(ax, 0, 10)
    axislegend(ax; position=:rt)
    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_zscore_timeseries(t_obs, z_post_det, z_post_sde, z_pred_det, z_pred_sde;
                           z_post_sde_x23=nothing, z_pred_sde_x23=nothing, outpath=nothing) -> Figure

Time series of z-scores for posterior (solid) vs smoother (dashed).
"""
function plot_zscore_timeseries(t_obs, z_post_det, z_post_sde, z_pred_det, z_pred_sde;
    z_post_sde_x23=nothing, z_pred_sde_x23=nothing, outpath=nothing)
    fig = Figure(; size=(PDF_FULL, round(Int, PDF_FULL * 600/1000)), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1]; xlabel="Observation time (t.u.)", ylabel="z-score (standardized error)",
        title="Z-scores vs time: posterior (solid) vs prediction (dashed)")

    scatterlines!(ax, t_obs, z_pred_det; color=COLOR_ODE, linewidth=2.0, linestyle=:dash,
        marker=:circle, markersize=6, label="smoother — det. truth")
    scatterlines!(ax, t_obs, z_pred_sde; color=COLOR_SDE, linewidth=2.0, linestyle=:dash,
        marker=:circle, markersize=6, label="smoother — SDE(x₁) truth")
    if !isnothing(z_pred_sde_x23)
        scatterlines!(ax, t_obs, z_pred_sde_x23; color=COLOR_SDE_X23, linewidth=2.0, linestyle=:dash,
            marker=:circle, markersize=6, label="smoother — SDE(x₂x₃) truth")
    end

    scatterlines!(ax, t_obs, z_post_det; color=COLOR_ODE, linewidth=2.5,
        marker=:circle, markersize=6, label="posterior — det. truth")
    scatterlines!(ax, t_obs, z_post_sde; color=COLOR_SDE, linewidth=2.5,
        marker=:circle, markersize=6, label="posterior — SDE(x₁) truth")
    if !isnothing(z_post_sde_x23)
        scatterlines!(ax, t_obs, z_post_sde_x23; color=COLOR_SDE_X23, linewidth=2.5,
            marker=:circle, markersize=6, label="posterior — SDE(x₂x₃) truth")
    end

    # Reference bands at ±1, ±2, ±3 σ
    hlines!(ax, [0.0]; color=(:black, 0.3), linewidth=1)
    for σ in [1, 2, 3]
        hlines!(ax, [σ, -σ]; color=(:gray, 0.2), linewidth=0.8, linestyle=:dot)
    end

    axislegend(ax; position=:lt)
    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

"""
    plot_tracking_skill(skill_det, skill_sde; skill_sde_x23=nothing, outpath=nothing) -> Figure

Histogram of true-state posterior quantiles (probability integral transform).
A well-calibrated filter produces a uniform distribution; the dashed line marks
the expected count under uniformity.
"""
function plot_tracking_skill(skill_det, skill_sde; skill_sde_x23=nothing, outpath=nothing)
    fig = Figure(; size=(PDF_HALF, round(Int, PDF_HALF * 450/900)), fontsize=FONT_SIZE)
    ax = Axis(fig[1, 1]; xlabel="True-state posterior quantile",
        ylabel="Count",
        title="Posterior calibration: deterministic vs SDE truth")

    edges = 0:0.1:1
    n_obs = length(skill_det)
    expected = n_obs / 10   # uniform expectation per bin

    hist!(ax, skill_det; bins=edges, color=(COLOR_ODE, 0.6), label="det. truth")
    hist!(ax, skill_sde; bins=edges, color=(COLOR_SDE, 0.6), label="SDE(x₁) truth")
    if !isnothing(skill_sde_x23)
        hist!(ax, skill_sde_x23; bins=edges, color=(COLOR_SDE_X23, 0.6), label="SDE(x₂x₃) truth")
    end
    hlines!(ax, [expected]; color=:black, linewidth=1.5, linestyle=:dash, label="uniform")

    xlims!(ax, 0, 1)
    axislegend(ax; position=:rt)
    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

# ---------------------------------------------------------------------------
# Calibration diagnostics: PIT and Talagrand rank histogram
# ---------------------------------------------------------------------------

"""
    _compute_pit(marg_history, x1_nodes, x1_true) -> Vector{Float64}

Probability Integral Transform for a sequence of x₁ marginal posteriors.
PIT[n] = ∫_{-∞}^{x1_true[n]} p_n(x₁) dx₁.
Under a calibrated marginal, PIT ~ Uniform(0,1) regardless of shape.
"""
function _compute_pit(marg_history, x1_nodes, x1_true)
    dx1 = length(x1_nodes) > 1 ? x1_nodes[2] - x1_nodes[1] : 1.0
    n_nodes = length(x1_nodes)
    pit = Vector{Float64}(undef, length(marg_history))
    for (n, (marg, xt)) in enumerate(zip(marg_history, x1_true))
        cdf = cumsum(marg) .* dx1
        total = cdf[end]
        total > 0 && (cdf ./= total)
        idx = searchsortedlast(x1_nodes, xt)
        if idx <= 0
            pit[n] = 0.0
        elseif idx >= n_nodes
            pit[n] = 1.0
        else
            t = (xt - x1_nodes[idx]) / (x1_nodes[idx+1] - x1_nodes[idx])
            pit[n] = clamp(cdf[idx] + t * (cdf[idx+1] - cdf[idx]), 0.0, 1.0)
        end
    end
    return pit
end

"""
    _compute_rank_hist(marg_history, x1_nodes, x1_true; K=19) -> Vector{Int}

Talagrand rank histogram: for each observation, draw K members from the
marginal posterior via inverse CDF and record the rank of x1_true among them
(rank ∈ 1..K+1). Under calibration, ranks are Uniform over 1..K+1.
"""
function _compute_rank_hist(marg_history, x1_nodes, x1_true; K=19)
    dx1 = length(x1_nodes) > 1 ? x1_nodes[2] - x1_nodes[1] : 1.0
    n_nodes = length(x1_nodes)
    ranks = Vector{Int}(undef, length(marg_history))
    for (n, (marg, xt)) in enumerate(zip(marg_history, x1_true))
        cdf = cumsum(marg) .* dx1
        total = cdf[end]
        total > 0 && (cdf ./= total)
        # Inverse-CDF sampling
        us = sort(rand(K))
        samples = Vector{Float64}(undef, K)
        for (m, u) in enumerate(us)
            idx = clamp(searchsortedfirst(cdf, u), 1, n_nodes)
            samples[m] = x1_nodes[idx]
        end
        ranks[n] = sum(samples .< xt) + 1  # ∈ 1..K+1
    end
    return ranks
end

"""
    plot_pit_rank_facet(...)  -> Figure

3-column (det / SDE(x₁) / SDE(x₂x₃)) × 3-row calibration diagnostic figure:
  Row 1: z-score KDE — filter (solid), smoother (dashed), N(0,1) reference (dotted)
  Row 2: PIT histogram — filter (opaque bars) + smoother (translucent bars), uniform reference
  Row 3: Talagrand rank histogram — filter (K ensemble members), uniform reference
"""
function plot_pit_rank_facet(
    filt_marg_det, filt_marg_sde, filt_marg_x23,
    smooth_marg_det, smooth_marg_sde, smooth_marg_x23,
    x1_nodes_det, x1_nodes_sde, x1_nodes_x23,
    x1_true_det, x1_true_sde, x1_true_x23,
    z_post_det, z_post_sde, z_post_x23,
    z_smooth_det, z_smooth_sde, z_smooth_x23;
    K_rank=19, outpath=nothing)

    function kde_curve(z, xs)
        n = length(z)
        iqr = quantile(z, 0.75) - quantile(z, 0.25)
        sigma = min(std(z), iqr / 1.34)
        h = max(1.06 * sigma * n^(-0.2), 0.15)
        return [mean(exp.(-0.5 .* ((x .- z) ./ h) .^ 2) ./ (h * sqrt(2π))) for x in xs]
    end

    xs_z     = range(-6, 6; length=400)
    norm_ref = exp.(.-0.5 .* xs_z .^ 2) ./ sqrt(2π)
    pit_edges = 0:0.1:1
    K1 = K_rank + 1

    cases = [
        ("det. truth",       COLOR_ODE,     x1_nodes_det, x1_true_det,
         filt_marg_det,  smooth_marg_det,  z_post_det,  z_smooth_det),
        ("SDE(x₁) truth",   COLOR_SDE,     x1_nodes_sde, x1_true_sde,
         filt_marg_sde,  smooth_marg_sde,  z_post_sde,  z_smooth_sde),
        ("SDE(x₂x₃) truth", COLOR_SDE_X23, x1_nodes_x23, x1_true_x23,
         filt_marg_x23, smooth_marg_x23,  z_post_x23,  z_smooth_x23),
    ]

    fig = Figure(; size=(PDF_FULL, round(Int, PDF_FULL * 1.1)), fontsize=FONT_SIZE)
    kde_axes = Axis[]

    for (ci, (label, col, x1_nodes, x1_true,
              filt_marg, smooth_marg, z_filt, z_smooth)) in enumerate(cases)

        pit_filt   = _compute_pit(filt_marg,   x1_nodes, x1_true)
        pit_smooth = _compute_pit(smooth_marg, x1_nodes, x1_true)
        ranks_filt = _compute_rank_hist(filt_marg, x1_nodes, x1_true; K=K_rank)

        n_obs = length(pit_filt)
        exp_pit  = n_obs * 0.1          # expected count per 0.1-wide PIT bin
        exp_rank = n_obs / K1           # expected count per rank bin

        # ── Row 1: z-score KDE ──────────────────────────────────────────────
        ax1 = Axis(fig[1, ci]; title=label, xticks=LinearTicks(5))
        hideydecorations!(ax1; grid=false)
        hidexdecorations!(ax1; grid=false, ticks=false, ticklabels=true)
        lines!(ax1, xs_z, kde_curve(z_filt, xs_z);
            color=col, linewidth=2.0, label="filter")
        lines!(ax1, xs_z, kde_curve(z_smooth, xs_z);
            color=(col, 0.55), linewidth=2.0, linestyle=:dash, label="smoother")
        lines!(ax1, xs_z, norm_ref;
            color=(:black, 0.4), linewidth=1.5, linestyle=:dot, label="N(0,1)")
        vlines!(ax1, [0.0]; color=(:black, 0.2), linewidth=1)
        xlims!(ax1, -6, 6)
        ci == 1 && axislegend(ax1; position=:lt, labelsize=FONT_SIZE - 1)
        push!(kde_axes, ax1)

        # ── Row 2: PIT histogram ─────────────────────────────────────────────
        ax2 = Axis(fig[2, ci];
            xlabel=ci == 2 ? "PIT  =  CDF(x₁_true)" : "",
            ylabel=ci == 1 ? "Count" : "",
            title=ci == 1 ? "PIT histogram" : "")
        hideydecorations!(ax2; grid=false, label=ci != 1, ticklabels=ci != 1, ticks=ci != 1)
        hist!(ax2, pit_filt;   bins=pit_edges, color=(col, 0.75), label="filter")
        hist!(ax2, pit_smooth; bins=pit_edges, color=(col, 0.25),
              strokecolor=(col, 0.7), strokewidth=1.2, label="smoother")
        hlines!(ax2, [exp_pit]; color=:black, linewidth=1.5, linestyle=:dash, label="uniform")
        xlims!(ax2, 0, 1)
        ci == 1 && axislegend(ax2; position=:rt, labelsize=FONT_SIZE - 1)

        # ── Row 3: Talagrand rank histogram ─────────────────────────────────
        ax3 = Axis(fig[3, ci];
            xlabel=ci == 2 ? "Rank  (1 = below all K=$(K_rank) members)" : "",
            ylabel=ci == 1 ? "Count" : "",
            title=ci == 1 ? "Talagrand rank histogram (K=$(K_rank))" : "")
        hideydecorations!(ax3; grid=false, label=ci != 1, ticklabels=ci != 1, ticks=ci != 1)
        hist!(ax3, float.(ranks_filt); bins=0.5:1.0:(K1 + 0.5), color=(col, 0.75))
        hlines!(ax3, [exp_rank]; color=:black, linewidth=1.5, linestyle=:dash, label="uniform")
        xlims!(ax3, 0.5, K1 + 0.5)
        ci == 1 && axislegend(ax3; position=:rt, labelsize=FONT_SIZE - 1)
    end

    linkxaxes!(kde_axes...)
    Label(fig[1, 0], "density";       rotation=π/2, tellheight=false)
    Label(fig[2, 0], "Count";         rotation=π/2, tellheight=false)
    Label(fig[3, 0], "Count";         rotation=π/2, tellheight=false)
    colgap!(fig.layout, 8)
    rowgap!(fig.layout, 10)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end

# ---------------------------------------------------------------------------
# Smoother comparison: capped (max_ratio=100) vs uncapped (max_ratio=Inf)
# ---------------------------------------------------------------------------

"""
    plot_smoother_comparison_all(z_cap_det, z_unc_det, skill_cap_det, skill_unc_det,
                                 z_cap_sde, z_unc_sde, skill_cap_sde, skill_unc_sde,
                                 z_cap_x23, z_unc_x23, skill_cap_x23, skill_unc_x23;
                                 outpath=nothing) -> Figure

Three-row panel comparing capped (max_ratio=100) vs uncapped RTS smoother
across all three DA cases (det truth, SDE(x₁), SDE(x₂x₃)).
Left column: z-score KDE overlay with N(0,1) reference.
Right column: skill score q time series.
"""
function plot_smoother_comparison_all(
    z_cap_det, z_unc_det, skill_cap_det, skill_unc_det,
    z_cap_sde, z_unc_sde, skill_cap_sde, skill_unc_sde,
    z_cap_x23, z_unc_x23, skill_cap_x23, skill_unc_x23;
    outpath=nothing)

    fig = Figure(; size=(PDF_FULL, round(Int, PDF_FULL * 1.1)), fontsize=FONT_SIZE)

    cases = [
        ("ODE truth",        z_cap_det, z_unc_det, skill_cap_det, skill_unc_det, COLOR_ODE),
        ("SDE(x₁) truth",   z_cap_sde, z_unc_sde, skill_cap_sde, skill_unc_sde, COLOR_SDE),
        ("SDE(x₂x₃) truth", z_cap_x23, z_unc_x23, skill_cap_x23, skill_unc_x23, COLOR_SDE_X23),
    ]

    function silverman_kde_local(z)
        n = length(z)
        σ̂ = min(std(z), (quantile(z, 0.75) - quantile(z, 0.25)) / 1.34)
        h = max(1.06 * σ̂ * n^(-0.2), 0.05)
        xs = range(min(minimum(z) - 3h, -4.0), max(maximum(z) + 3h, 4.0); length=200)
        ys = [mean(exp(-0.5 * ((x - zi) / h)^2) / (h * sqrt(2π)) for zi in z) for x in xs]
        return collect(xs), ys
    end

    xs_ref = range(-4, 4; length=300)

    for (row, (lbl, z_cap, z_unc, sk_cap, sk_unc, col)) in enumerate(cases)
        ax_z = Axis(fig[row, 1];
            xlabel=row == 3 ? "z-score" : "",
            ylabel="density",
            title=row == 1 ? "Smoother z-score KDE" : "")
        ax_q = Axis(fig[row, 2];
            xlabel=row == 3 ? "Observation index" : "",
            ylabel="Skill q  ($lbl)",
            title=row == 1 ? "Smoother skill score" : "")

        xs_cap, ys_cap = silverman_kde_local(z_cap)
        xs_unc, ys_unc = silverman_kde_local(z_unc)

        lines!(ax_z, xs_ref, exp.(.-0.5 .* xs_ref .^ 2) ./ sqrt(2π);
            color=(:black, 0.35), linewidth=1.2, linestyle=:dash, label="N(0,1)")
        lines!(ax_z, xs_cap, ys_cap; color=(col, 0.9), linewidth=2.0, label="Capped ≤100")
        lines!(ax_z, xs_unc, ys_unc; color=(col, 0.55), linewidth=2.0,
            linestyle=:dashdot, label="Uncapped")
        xlims!(ax_z, -5, 5)
        text!(ax_z, -4.7, maximum(ys_cap) * 0.92;
            text="σ(cap)=$(round(std(z_cap),digits=2))  σ(unc)=$(round(std(z_unc),digits=2))",
            fontsize=FONT_SIZE - 2, align=(:left, :top))
        row == 1 && axislegend(ax_z; position=:lt)

        lines!(ax_q, 1:length(sk_cap), sk_cap; color=(col, 0.9), linewidth=1.8, label="Capped ≤100")
        lines!(ax_q, 1:length(sk_unc), sk_unc; color=(col, 0.55), linewidth=1.8,
            linestyle=:dashdot, label="Uncapped")
        hlines!(ax_q, [0.5]; color=(:black, 0.4), linewidth=1.2, linestyle=:dot, label="q=0.5")
        ylims!(ax_q, 0, 1)
        row == 1 && axislegend(ax_q; position=:rb)
    end

    Label(fig[0, :]; text="RTS smoother: capped (ratio ≤ 100) vs uncapped",
        fontsize=FONT_SIZE + 1, halign=:center)

    isnothing(outpath) || save_figure(fig, outpath)
    return fig
end
