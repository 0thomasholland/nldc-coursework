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

plot_section_3_enkf_det()
plot_section_4_enkf_sde()
plot_section_5_enkf_forecast()
plot_section_6_bifurcation()
plot_section_7_enkf_sensitivity()

println("\n=== All figures done! ===")
