"""
push_video.jl — 15fps video of the 3D ensemble distribution pushed forward
from a single attractor point.

Run from the code/ directory:
  julia --project --threads=auto push_video.jl
"""

using Pkg;
Pkg.activate(@__DIR__);

include("src/SpringSlider.jl");
using .SpringSlider;
using DifferentialEquations, StochasticDiffEq
using JLD2, CairoMakie, ProgressMeter, Random

const FIGURES_DIR = joinpath(@__DIR__, "..", "figures")
const PDF_DIR = joinpath(@__DIR__, "..", "report", "figures")
mkpath(FIGURES_DIR)
mkpath(PDF_DIR)
set_pdf_dir(PDF_DIR)

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
jldopen(joinpath(@__DIR__, "data", "sde_ensembles.jld2"), "r") do f
    global u0_sde = f["u0_sde"]
end
jldopen(joinpath(@__DIR__, "data", "deterministic.jld2"), "r") do f
    global t_det = f["t"]
    global x_det = f["x"]
end

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
const T_SDE_START = 400.0
const T_END_OFFSET = 180.0          # simulate 90 time units forward
const DT_SAVE = 0.5           # one frame per 0.5 time units → 180 frames
const N_PUSH = 1000
const σ_PUSH = 0.001

include("params.jl")

p_push = make_params(; σ=σ_PUSH)
tspan_push = (T_SDE_START, T_SDE_START + T_END_OFFSET)
save_times = collect(T_SDE_START:DT_SAVE:T_SDE_START+T_END_OFFSET)
n_frames = length(save_times)

# ---------------------------------------------------------------------------
# Run ensemble (save every DT_SAVE)
# ---------------------------------------------------------------------------
println("Running $N_PUSH trajectories × $n_frames frames ($(Threads.nthreads()) threads)...")

# clouds[frame, coord, traj] — NaN so unstable trajectories are invisible
clouds = fill(NaN, n_frames, 3, N_PUSH)

prog_push = Progress(N_PUSH, 1, "  Running ensemble: ")
Threads.@threads for itraj in 1:N_PUSH
    rng_push = Random.MersenneTwister(RNG_SEED_SDE_PUSH_BASE + itraj)
    prob = SDEProblem(ode!, sde_diffusion!, u0_sde, tspan_push, p_push)
    sol = solve(prob, EulerHeun();
        dt=0.001, saveat=save_times, save_start=true, verbose=false, rng=rng_push)
    n = min(size(sol, 2), n_frames)
    clouds[1:n, :, itraj] = Array(sol)[:, 1:n]'
    next!(prog_push)
end

println("Ensemble done.")

# ---------------------------------------------------------------------------
# Deterministic attractor background (full trajectory)
# ---------------------------------------------------------------------------
det_x1 = x_det[1, :]
det_x2 = x_det[2, :]
det_x3 = x_det[3, :]

# Fixed axis limits from attractor + a little padding
x1_lo, x1_hi = minimum(det_x1) - 0.3, maximum(det_x1) + 0.3
x2_lo, x2_hi = minimum(det_x2) - 0.3, maximum(det_x2) + 0.3
x3_lo, x3_hi = minimum(det_x3) - 0.3, maximum(det_x3) + 0.3

# Colormap range: fix to the full x₃ range across all frames (ignore NaN)
x3_all = clouds[:, 3, :]
cmap_lo, cmap_hi = minimum(filter(!isnan, x3_all)), maximum(filter(!isnan, x3_all))

# ---------------------------------------------------------------------------
# Render video
# ---------------------------------------------------------------------------
outpath = joinpath(FIGURES_DIR, "fig3f_push_3d.mp4")
println("Rendering $n_frames frames → $outpath  (15 fps)")

fig = Figure(; size=(800, 700), fontsize=13)
ax = Axis3(fig[1, 1];
    xlabel="x₁", ylabel="x₂", zlabel="x₃",
    title="",
    azimuth=1.3π, elevation=0.15π)

# Static attractor wire
lines!(ax, det_x1, det_x2, det_x3; color=(:grey60, 0.25), linewidth=0.6)

# Colorbar (drawn once, stays fixed)
dummy_sc = scatter!(ax, [u0_sde[1]], [u0_sde[2]], [u0_sde[3]];
    color=[0.0], colormap=:viridis, colorrange=(cmap_lo, cmap_hi),
    markersize=0)
Colorbar(fig[1, 2], dummy_sc; label="x₃  (depth)", height=Relative(0.6))

prog_vid = Progress(n_frames, 1, "  Rendering video: ")
record(fig, outpath; framerate=15) do io
    for frame in 1:n_frames
        t_off = save_times[frame] - T_SDE_START
        pts = clouds[frame, :, :]   # 3 × N_PUSH

        empty!(ax)

        # Redraw static attractor
        lines!(ax, det_x1, det_x2, det_x3; color=(:grey60, 0.25), linewidth=0.6)

        # Ensemble cloud coloured by x₃ (drop trajectories that went unstable)
        ok = .!isnan.(pts[1, :])
        if any(ok)
            scatter!(ax, pts[1, ok], pts[2, ok], pts[3, ok];
                color=pts[3, ok], colormap=:viridis,
                colorrange=(cmap_lo, cmap_hi),
                markersize=5, alpha=0.45)
        end

        # IC marker at t=0
        if frame == 1
            scatter!(ax, [u0_sde[1]], [u0_sde[2]], [u0_sde[3]];
                color=:gold, strokecolor=:black, strokewidth=1.5,
                markersize=14, marker=:star5)
        end

        ax.title = "t = $(round(t_off, digits=1))"
        ax.limits = ((x1_lo, x1_hi), (x2_lo, x2_hi), (x3_lo, x3_hi))

        recordframe!(io)
        next!(prog_vid)
    end
end

println("Video saved → $outpath")
