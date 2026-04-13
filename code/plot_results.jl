"""
Generate all figures from pre-computed data files.

Run after compute_all.jl (or individual compute scripts):
  julia --project plot_results.jl

This is a thin wrapper around plot_sections.jl — each section is now a
callable function, also used by plot_worker.jl for overlapped execution.
"""

using JLD2, Statistics, LinearAlgebra
using CairoMakie

include("src/SpringSlider.jl");
using .SpringSlider;

include("params.jl")

const DATA_DIR = joinpath(@__DIR__, "data")
const FIGURES_DIR = joinpath(@__DIR__, "..", "figures")
const PDF_DIR = joinpath(@__DIR__, "..", "report", "figures")

mkpath(FIGURES_DIR)
mkpath(PDF_DIR)
set_pdf_dir(PDF_DIR)

include("plot_sections.jl")

println("=== Generating Figures ===")

plot_section_1_deterministic()
plot_section_2_sde()

# Compute shared y-limits across all 3 assimilation plots
assim_ylims = let
    files = [joinpath(DATA_DIR, f) for f in ("bayes_det.jld2", "bayes_sde.jld2", "bayes_sde_x23.jld2")]
    ylo_global, yhi_global = Inf, -Inf
    for fpath in files
        isfile(fpath) || continue
        jldopen(fpath, "r") do d
            nodes = d["x1_nodes"]
            all_marg = Float64[]
            for key in ("post_marg_dense", "smoother_marginals")
                haskey(d, key) || continue
                for m in d[key]
                    append!(all_marg, m)
                end
            end
            isempty(all_marg) && return
            mass = vec(sum(reshape(all_marg, length(nodes), :), dims=2))
            threshold = 0.005 * maximum(mass)
            active = nodes[mass .> threshold]
            isempty(active) && return
            pad = max(0.3 * (active[end] - active[1]), 0.3)
            ylo_global = min(ylo_global, active[1] - pad)
            yhi_global = max(yhi_global, active[end] + pad)
        end
    end
    isinf(ylo_global) ? nothing : (ylo_global, yhi_global)
end

plot_section_3_bayes_det(; shared_ylims=assim_ylims)
plot_section_4_bayes_sde(; shared_ylims=assim_ylims)
plot_section_5_event_forecast()
plot_section_6_bifurcation()
plot_section_7_interval_sensitivity()

println("\n=== All figures done! ===")
