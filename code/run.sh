#!/bin/bash
set -e

echo "Moving data to old"
mkdir -p "./data/old"
find ./data/ -maxdepth 1 -type f -exec mv {} ./data/old/ \;

echo "Moving figures to old"
mkdir -p "../report/figures/old"
find ../report/figures/ -maxdepth 1 -type f -exec mv {} ../report/figures/old/ \;
mkdir -p "../figures/old"
find ../figures/ -maxdepth 1 -type f -exec mv {} ../figures/old/ \;

echo "Running code system"

echo "Running Deterministic Analysis"
julia --project --threads=auto deterministic_analysis.jl

echo "Running SDE Analysis"
julia --project --threads=auto sde_analysis.jl             # Section 2 — needs deterministic.jld2

echo "Running Bayesian Deterministic Analysis"
julia --project --threads=auto bayes_deterministic.jl      # Section 3 — needs deterministic.jld2, generates bayes_det.jld2

echo "Running Bayesian SDE Truth Analysis"
julia --project --threads=auto bayes_sde_truth.jl          # Section 4 — needs deterministic.jld2 + bayes_det.jld2

echo "Running Event Forecasting Analysis"
julia --project --threads=auto event_forecasting.jl        # Extension — needs deterministic.jld2

echo "Running Bifurcation Analysis"
julia --project --threads=auto bifurcation.jl

echo "Running Video Generation"
julia --project --threads=auto push_video.jl

echo "Running Predictability Analysis"
julia --project --threads=auto predictability.jl

echo "Running Kullback-Leibler Analysis"
julia --project --threads=auto kl_analysis.jl

echo "Running Interval Sensitivity Analysis"
julia --project --threads=auto interval_sensitivity.jl

echo "Done"
