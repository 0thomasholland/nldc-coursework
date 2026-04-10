"""
Extension helper: KL divergence from saved Bayesian assimilation results.

Loads the 1-D x₁ marginal histories already saved by bayes_deterministic.jl and
bayes_sde_truth.jl, computes D_KL(posterior ‖ prediction) at each analysis step
from those marginals, and saves the KL-divergence figures.

This avoids re-running the expensive grid-based Bayes loops.

Note: this computes the KL on the x₁ marginal, which equals ∫ p(x₁)log[p(x₁)/q(x₁)]dx₁.
This is a lower bound to the full 3-D KL (data-processing inequality) but is the
physically natural quantity since x₁ is the observed variable.

Run from the code/ directory:
  julia --project kl_analysis.jl
"""

using JLD2

include("src/SpringSlider.jl"); using .SpringSlider

const FIGURES_DIR = joinpath(@__DIR__, "..", "figures")
const PDF_DIR    = joinpath(@__DIR__, "..", "report", "figures")
const DATA_DIR    = joinpath(@__DIR__, "data")
mkpath(FIGURES_DIR)
set_pdf_dir(PDF_DIR)

# ---------------------------------------------------------------------------
# KL divergence on 1-D marginal
# ---------------------------------------------------------------------------
function kl_marginal(p_post::Vector{Float64}, p_pred::Vector{Float64},
                     dx::Float64; ε=1e-300)
    kl = 0.0
    for (pp, pq) in zip(p_post, p_pred)
        pp > ε || continue
        kl += pp * log(pp / max(pq, ε)) * dx
    end
    return kl
end

# ---------------------------------------------------------------------------
# Deterministic truth
# ---------------------------------------------------------------------------
det_file = joinpath(DATA_DIR, "bayes_det.jld2")
if isfile(det_file)
    println("Loading $(det_file)...")
    jldopen(det_file, "r") do f
        global t_obs_det       = f["t_obs"]
        global x_true_det      = f["x_true_obs"]
        global x1_nodes_det    = f["x1_nodes"]
        global prior_marg_det  = f["prior_marg_hist"]
        global post_marg_det   = f["post_marg_hist"]
    end
    dx_det = x1_nodes_det[2] - x1_nodes_det[1]
    kl_det = [kl_marginal(post_marg_det[n], prior_marg_det[n], dx_det)
              for n in eachindex(prior_marg_det)]
    println("  Det KL range: $(round(minimum(kl_det),digits=3)) – $(round(maximum(kl_det),digits=3))")

    plot_kl_divergence(t_obs_det, kl_det, x_true_det[1, :];
        title="Deterministic truth",
        outpath=joinpath(FIGURES_DIR, "figE2a_kl_det.png"))
    println("  Saved figE2a_kl_det.png")

    # Save KL values alongside the original data
    jldopen(det_file, "a+") do f
        haskey(f, "kl_hist_marginal") && delete!(f, "kl_hist_marginal")
        f["kl_hist_marginal"] = kl_det
    end
else
    println("WARN: $(det_file) not found — run bayes_deterministic.jl first")
    kl_det = nothing
end

# ---------------------------------------------------------------------------
# SDE truth
# ---------------------------------------------------------------------------
sde_file = joinpath(DATA_DIR, "bayes_sde.jld2")
if isfile(sde_file)
    println("Loading $(sde_file)...")
    jldopen(sde_file, "r") do f
        global t_obs_sde       = f["t_obs_abs"]
        global x_sde_at_obs    = f["x_sde_at_obs"]
        global x1_nodes_sde    = f["x1_nodes"]
        global prior_marg_sde  = f["prior_marg_hist"]
        global post_marg_sde   = f["post_marg_hist"]
    end
    dx_sde = x1_nodes_sde[2] - x1_nodes_sde[1]
    kl_sde = [kl_marginal(post_marg_sde[n], prior_marg_sde[n], dx_sde)
              for n in eachindex(prior_marg_sde)]
    println("  SDE KL range: $(round(minimum(kl_sde),digits=3)) – $(round(maximum(kl_sde),digits=3))")

    plot_kl_divergence(t_obs_sde, kl_sde, x_sde_at_obs[1, :];
        title="SDE truth, det. model",
        outpath=joinpath(FIGURES_DIR, "figE2b_kl_sde.png"))
    println("  Saved figE2b_kl_sde.png")

    jldopen(sde_file, "a+") do f
        haskey(f, "kl_hist_marginal") && delete!(f, "kl_hist_marginal")
        f["kl_hist_marginal"] = kl_sde
    end
else
    println("WARN: $(sde_file) not found — run bayes_sde_truth.jl first")
    kl_sde = nothing
end

# ---------------------------------------------------------------------------
# Combined comparison plot (det vs SDE KL on same axes)
# ---------------------------------------------------------------------------
if !isnothing(kl_det) && !isnothing(kl_sde)
    using CairoMakie
    fig = Figure(; size=(PDF_COL, round(Int, PDF_COL * 450/1000)), fontsize=FONT_SIZE)
    ax  = Axis(fig[1, 1];
        xlabel = "Observation time  t",
        ylabel = "D_KL(post ‖ prior)  [x₁ marginal]",
        title  = "Per-step information gain: det. truth vs SDE truth")
    lines!(ax,  t_obs_det, kl_det; color=(:royalblue, 0.5), linewidth=1.5)
    scatter!(ax, t_obs_det, kl_det; color=:royalblue, markersize=7, label="Det. truth")
    lines!(ax,  t_obs_sde, kl_sde; color=(:crimson, 0.5), linewidth=1.5)
    scatter!(ax, t_obs_sde, kl_sde; color=:crimson, markersize=7, label="SDE truth")
    axislegend(ax; position=:lt)
    save_figure(fig, joinpath(FIGURES_DIR, "figE2c_kl_comparison.png"))
    println("  Saved figE2c_kl_comparison.png")
end

println("\n=== KL analysis complete ===")
