#!/bin/bash
set -e

cd "$(dirname "$0")"

echo "Moving data to old"
mkdir -p "./data/old"
find ./data/ -maxdepth 1 -type f -exec mv {} ./data/old/ \;

echo "Moving figures to old"
mkdir -p "../report/figures/old"
find ../report/figures/ -maxdepth 1 -type f -exec mv {} ../report/figures/old/ \;
mkdir -p "../figures/old"
find ../figures/ -maxdepth 1 -type f -exec mv {} ../figures/old/ \;

echo "=== Running computations ==="
julia --project --threads=auto compute_all.jl
COMPUTE_EXIT=$?

if [ $COMPUTE_EXIT -ne 0 ]; then
    echo "Compute failed (exit $COMPUTE_EXIT)"
    exit $COMPUTE_EXIT
fi

echo "=== Generating Figures ==="
julia --project --threads=auto plot_results.jl
PLOT_EXIT=$?

echo "=== Running video generation ==="
julia --project --threads=auto compute_push_video.jl

echo "Done (compute=$COMPUTE_EXIT, plot=$PLOT_EXIT)"
exit $((COMPUTE_EXIT + PLOT_EXIT))
