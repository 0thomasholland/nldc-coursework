current_path=$(pwd)

echo "Moving data to old"
# move ./data to ./data/old/
if [ -d "./data/old" ]; then
    echo "Directory ./data/old already exists, moving files to it"
else
    echo "Directory ./data/old does not exist, creating it"
    mkdir -p "./data/old"
fi

find ./data/ -type f -exec mv {} ./data/old/ \;

echo "Moving figures to ./old/"
# get current path, find report/figures/ move all files to report/figures/old/
# get current path
# find ../report/figures/ move all files to report/figures/old/
if [ -d "../report/figures/old" ]; then
    echo "Directory ../report/figures/old already exists, moving files to it"
else
    echo "Directory ../report/figures/old does not exist, creating it"
    mkdir -p "../report/figures/old"
fi

find ../report/figures/ -type f -exec mv {} ../report/figures/old/ \;

echo "Running code system"

# run code system
echo "Running Deterministic Analysis"
julia --project --threads=auto deterministic_analysis.jl

echo "Running SDE Analysis"
julia --project --threads=auto deterministic_analysis.jl   # Section 1 — generates deterministic.jld2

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
