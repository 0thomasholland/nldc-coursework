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

echo "=== Running computations ==="

echo "[1/7] Deterministic analysis"
julia --project --threads=auto compute_1_deterministic.jl

echo "[2/7] SDE ensemble"
julia --project --threads=auto compute_2_sde.jl

echo "[3/7] Bayesian DA"
julia --project --threads=auto compute_3_bayes.jl

echo "[4/7] Event forecasting"
julia --project --threads=auto compute_4_event_forecast.jl

echo "[5/7] Bifurcation diagram"
julia --project --threads=auto compute_5_bifurcation.jl

echo "[6/7] Predictability horizon"
julia --project --threads=auto compute_6_predictability.jl

echo "[7/7] Interval sensitivity"
julia --project --threads=auto compute_7_interval_sensitivity.jl

echo "=== Running video generation ==="
julia --project --threads=auto compute_push_video.jl

echo "=== Running plot generation ==="
julia --project --threads=auto plot_results.jl

echo "Done"
