"""
Extension: Event-based Bayesian forward forecasting.

Observation scheme: for each of N_EVENTS=15 detected stick-slip (earthquake)
events, take a burst of N_OBS_PER_EVENT=5 observations spaced DT_BURST=2.0
time units apart and centred on the event peak.  This concentrates data near
the most dynamically informative moments and mirrors what a triggered
seismic network would record.

After assimilating all 75 observations the final posterior is propagated
forward freely (no further observations) for N_FORECAST=10 more events.
At each forecast sub-step the script records:
  • P(x₁ > threshold)  — probability of an ongoing earthquake
  • Posterior mean and std of x₁
  • True x₁ from the truth trajectory

Both the matched case (ODE truth, deterministic model) and the mismatched
case (SDE truth, deterministic model) are run side by side.

Run from the code/ directory (multi-threading strongly recommended):
  julia --project --threads=auto event_forecasting.jl
"""

using DifferentialEquations, StochasticDiffEq
using Interpolations
using JLD2, Statistics, LinearAlgebra, Random

include("src/SpringSlider.jl");
using .SpringSlider;

const FIGURES_DIR = joinpath(@__DIR__, "..", "figures")
const PDF_DIR = joinpath(@__DIR__, "..", "report", "figures")
const DATA_DIR = joinpath(@__DIR__, "data")
mkpath(FIGURES_DIR)
mkpath(DATA_DIR)
set_pdf_dir(PDF_DIR)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
const _log_io = open(joinpath(DATA_DIR, "event_forecast_log.txt"), "w")
tlog(args...) = (Base.println(args...); Base.println(_log_io, args...); flush(_log_io))

tlog("Threads available: $(Threads.nthreads())")

# ---------------------------------------------------------------------------
# Load deterministic trajectory
# ---------------------------------------------------------------------------
det_file = joinpath(DATA_DIR, "deterministic.jld2")
isfile(det_file) || error("Run deterministic_analysis.jl first to generate deterministic.jld2")
jldopen(det_file, "r") do f
    global t_det = f["t"]
    global x_det = f["x"]
    global λ_det = f["λ"]
end
λ₁ = λ_det[1]
lyapunov_time = 1 / λ₁
tlog("Lyapunov time τ_L = $(round(lyapunov_time, digits=3))")
tlog("Total deterministic trajectory: t ∈ [$(t_det[1]), $(t_det[end])]")

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
p_det = make_params()           # deterministic system

const N_EVENTS = 15    # events to assimilate (for event time reference only)
const N_OBS_PER_EVENT = 5     # observations per burst (deprecated — using regular spacing now)
const DT_BURST = 2.0   # spacing within burst (deprecated — using regular spacing now)
const N_FORECAST = 10    # future events to predict
const DT_SUB_MAX = 4.0   # max sub-step during assimilation (matches bayes_det DT_OBS)
const DT_FORECAST_SUB = 2.0   # sub-step size during forecast
const DT_OBS_REGULAR = 10.0   # regular observation spacing (time units) during assimilation
const N_GRID = 50    # assimilation grid resolution
const N_GRID_FORECAST = 30    # forecast grid resolution (coarser for speed)
const σ_OBS = 0.05  # observation noise std
const σ_PRIOR = 1.5   # prior std (same as other scripts)
const σ_SDE = 0.01   # SDE noise amplitude — matches Gualandi et al. physical noise scale
const ν_RAD = 0.001  # small radiation damping — consistent with deterministic run (~1% effect)
const X1_SLIP_THRESHOLD = 2.0   # earthquake threshold
const T_EVENT_WINDOW = 10.0    # prospective window for event probability (time units)
const WARMUP_IDX = 200   # skip first 200 post-transient steps (~20 time units)

# ---------------------------------------------------------------------------
# Event detection: find N_EVENTS stick-slip peaks in deterministic trajectory
# ---------------------------------------------------------------------------
tlog("\n--- Detecting stick-slip events ---")
dt_det = t_det[2] - t_det[1]   # = 0.1

event_peak_indices = let
    peaks = Int[]
    in_ev = false
    for i in (WARMUP_IDX+1):length(t_det)-1
        if !in_ev && x_det[1, i-1] < X1_SLIP_THRESHOLD && x_det[1, i] >= X1_SLIP_THRESHOLD
            window_end = min(i + 50, length(t_det))
            peak_offset = argmax(x_det[1, i:window_end]) - 1
            push!(peaks, i + peak_offset)
            in_ev = true
        elseif in_ev && x_det[1, i] < X1_SLIP_THRESHOLD
            in_ev = false
        end
    end
    peaks
end

if length(event_peak_indices) < N_EVENTS + N_FORECAST
    error("Not enough stick-slip events in trajectory: found $(length(event_peak_indices)), need $(N_EVENTS + N_FORECAST)")
end

# Ensure the first event leaves room for the leading half of the burst
min_start_idx = WARMUP_IDX + round(Int, (N_OBS_PER_EVENT ÷ 2) * DT_BURST / dt_det) + 10
first_usable = findfirst(idx -> idx > min_start_idx, event_peak_indices)
isnothing(first_usable) && error("No events after the warm-up window")
event_peak_indices = event_peak_indices[first_usable:first_usable+N_EVENTS+N_FORECAST-1]

assimilation_event_indices = event_peak_indices[1:N_EVENTS]
future_event_indices = event_peak_indices[N_EVENTS+1:end]

event_times = t_det[assimilation_event_indices]
future_event_times = t_det[future_event_indices]

tlog("Assimilation events ($(N_EVENTS)):")
for (i, t) in enumerate(event_times)
    tlog("  Event $i: t = $(round(t, digits=1))")
end
tlog("Future events ($(N_FORECAST)):")
for (i, t) in enumerate(future_event_times)
    tlog("  Event $i: t = $(round(t, digits=1))")
end

# ---------------------------------------------------------------------------
# Observation times: regularly spaced during assimilation phase
# ---------------------------------------------------------------------------
# Use first and last event times as assimilation window bounds
t_assim_start = event_times[1] - DT_BURST      # slight buffer before first event
t_assim_end = event_times[end] + 15.0          # extended buffer to capture the final slip jump
# Create regularly spaced observations
t_obs_all = collect(t_assim_start:DT_OBS_REGULAR:t_assim_end)
n_obs_total = length(t_obs_all)
tlog("\nTotal observations: $n_obs_total (regular spacing Δt = $DT_OBS_REGULAR)")
tlog("Assimilation window: t ∈ [$(round(t_obs_all[1], digits=1)), $(round(t_obs_all[end], digits=1))]")

# ---------------------------------------------------------------------------
# Grids
# ---------------------------------------------------------------------------
traj_full = x_det'   # n_t × 3 (for make_grid bounding box)
x1_nodes, x2_nodes, x3_nodes, _ = make_grid(traj_full; n_per_axis=N_GRID, margin=0.2)
x1f_nodes, x2f_nodes, x3f_nodes, _ = make_grid(traj_full; n_per_axis=N_GRID_FORECAST, margin=0.2)

tlog("\nAssimilation grid: $(N_GRID)³  x₁ ∈ [$(round(x1_nodes[1], digits=2)), $(round(x1_nodes[end], digits=2))]")
tlog("Forecast grid:     $(N_GRID_FORECAST)³")

# ---------------------------------------------------------------------------
# Climatological std (for skill horizon definition)
# ---------------------------------------------------------------------------
σ_climate = std(x_det[1, WARMUP_IDX:end])
tlog("\nClimatological std of x₁: $(round(σ_climate, digits=4))")

# ---------------------------------------------------------------------------
# Helper: nearest index in a sorted time array
# ---------------------------------------------------------------------------
function nearest_idx(t_arr, t_target)
    lo, hi = 1, length(t_arr)
    while hi - lo > 1
        mid = (lo + hi) ÷ 2
        t_arr[mid] <= t_target ? (lo = mid) : (hi = mid)
    end
    return abs(t_arr[lo] - t_target) <= abs(t_arr[hi] - t_target) ? lo : hi
end

# ---------------------------------------------------------------------------
# Main loop over truth cases
# ---------------------------------------------------------------------------
results = Dict{String,Any}()

for (case_name, truth_mode) in [("ODE", :det), ("SDE", :sde)]
    tlog("\n" * "="^60)
    tlog("  CASE: $case_name truth")
    tlog("="^60)

    # -----------------------------------------------------------------------
    # Generate truth trajectory
    # -----------------------------------------------------------------------
    t_start_sim = t_obs_all[1] - DT_BURST          # start slightly before first obs
    T_forecast_end = future_event_times[end] + 5.0   # end a little past last future event

    if truth_mode == :det
        # Use the pre-computed deterministic trajectory
        # (already extends far enough — trajectory goes to t≈4000)
        x_true_at_time = t -> x_det[:, nearest_idx(t_det, t)]
        x1_true_at_time = t -> x_det[1, nearest_idx(t_det, t)]
        tlog("Using deterministic truth trajectory")
    else
        # Generate SDE truth inline (same pattern as bayes_sde_truth.jl)
        tlog("Generating SDE truth (σ = $σ_SDE) ...")
        p_sde = make_params(; σ=σ_SDE, ν=ν_RAD)
        u0_sde = x_det[:, nearest_idx(t_det, t_start_sim)]
        rng_sde = Random.MersenneTwister(123)
        prob_sde = SDEProblem(ode!, sde_diffusion!, u0_sde,
            (t_start_sim, T_forecast_end + 5.0), p_sde;
            noise_rate_prototype=zeros(3))
        sol_sde = solve(prob_sde, EulerHeun(); dt=0.0005,
            saveat=0.1, verbose=false, rng=rng_sde)
        tlog("  SDE solved: $(length(sol_sde.t)) saved steps")
        t_sde = sol_sde.t
        x_sde = hcat(sol_sde.u...)   # 3 × n_t
        x_true_at_time = t -> x_sde[:, nearest_idx(t_sde, t)]
        x1_true_at_time = t -> x_sde[1, nearest_idx(t_sde, t)]
    end

    # High-resolution true trajectory for smooth plotting (native dt = 0.1)
    _t_hi = truth_mode == :det ? t_det : t_sde
    _x1_hi = truth_mode == :det ? x_det[1, :] : x_sde[1, :]
    _mask_hi = (_t_hi .>= t_obs_all[1] - DT_BURST) .& (_t_hi .<= T_forecast_end)
    t_true_hires = _t_hi[_mask_hi]
    x1_true_hires = _x1_hi[_mask_hi]

    # -----------------------------------------------------------------------
    # Synthetic noisy observations
    # -----------------------------------------------------------------------
    rng_obs = Random.MersenneTwister(42 + (truth_mode == :sde ? 1 : 0))
    x_true_obs_all = hcat([x_true_at_time(t) for t in t_obs_all]...)  # 3 × n_obs
    y_obs_all = x_true_obs_all[1, :] .+ σ_OBS .* randn(rng_obs, n_obs_total)

    # -----------------------------------------------------------------------
    # Prior
    # -----------------------------------------------------------------------
    μ_prior = [0.0, 0.0, 0.0]
    p_prior0 = gaussian_prior(x1_nodes, x2_nodes, x3_nodes, μ_prior, σ_PRIOR)
    tlog("\nInitial prior: N(0, σ=$σ_PRIOR)")

    # -----------------------------------------------------------------------
    # Assimilation loop (variable dt between observations)
    # -----------------------------------------------------------------------
    tlog("\n--- Assimilation phase ---")

    # Storage for assimilation diagnostics
    # Dense arrays (one entry per predict sub-step, posterior overwrites at obs times)
    t_assim_dense = Float64[]
    mean_x1_assim_dense = Float64[]
    std_x1_assim_dense = Float64[]
    x1_true_assim_dense = Float64[]
    p_event_assim = Float64[]  # dense: P(x₁ > threshold) at each sub-step

    p_current = copy(p_prior0)
    p_pred = similar(p_current)
    p_post = similar(p_current)
    p_sub = similar(p_current)

    # Prior time: one DT_BURST before first observation
    t_prev = t_obs_all[1] - DT_BURST

    for n in 1:n_obs_total
        t_n = t_obs_all[n]
        Δt = t_n - t_prev

        # Number of sub-steps to avoid large single ODE integration
        nsub = max(1, ceil(Int, Δt / DT_SUB_MAX))
        dt_sub = Δt / nsub

        # Prediction: advance PDF by Δt, recording prior mean/std at each sub-step
        copy!(p_sub, p_current)
        for s in 1:nsub
            predict_step!(p_pred, p_sub, x1_nodes, x2_nodes, x3_nodes,
                p_det, dt_sub; abstol=1e-8, reltol=1e-8)
            t_sub = t_prev + s * dt_sub
            μ_sub, σ²_sub = posterior_mean_var(p_pred, x1_nodes, x2_nodes, x3_nodes)
            push!(t_assim_dense, t_sub)
            push!(mean_x1_assim_dense, μ_sub[1])
            push!(std_x1_assim_dense, sqrt(max(σ²_sub[1], 0.0)))
            push!(x1_true_assim_dense, x1_true_at_time(t_sub))
            push!(p_event_assim, event_probability(p_pred, x1_nodes, x2_nodes, x3_nodes;
                threshold=X1_SLIP_THRESHOLD))
            copy!(p_sub, p_pred)
        end

        # Density-collapse guard (mirrors interval_sensitivity.jl)
        if maximum(p_pred) < 1e-30
            tlog("  WARNING: density collapsed before obs $n — reinitialising from prior")
            copy!(p_pred, p_prior0)
        end

        # Analysis: Bayes update with noisy observation
        analysis_step!(p_post, p_pred, x1_nodes, x2_nodes, x3_nodes,
            y_obs_all[n], σ_OBS)

        # Record diagnostics — overwrite last dense entry (prior at t_n) with posterior
        μ_po, σ²_po = posterior_mean_var(p_post, x1_nodes, x2_nodes, x3_nodes)
        mean_x1_assim_dense[end] = μ_po[1]
        std_x1_assim_dense[end] = sqrt(max(σ²_po[1], 0.0))
        p_event_assim[end] = event_probability(p_post, x1_nodes, x2_nodes, x3_nodes;
            threshold=X1_SLIP_THRESHOLD)

        # Progress logging at event peaks (obs 3 of each burst = centre)
        if mod(n - 3, N_OBS_PER_EVENT) == 0 && n >= 3
            ev_idx = (n - 3) ÷ N_OBS_PER_EVENT + 1
            tlog("  Event $ev_idx / $N_EVENTS  (t = $(round(t_n, digits=1)))" *
                 "  post.mean = $(round(μ_po[1], digits=3))" *
                 "  true x₁ = $(round(x_true_obs_all[1,n], digits=3))")
        end

        p_current = copy(p_post)
        t_prev = t_n
    end

    tlog("Assimilation complete.")

    # Convert to P(earthquake in next T_EVENT_WINDOW time units) via prospective max
    let dt_dense = length(t_assim_dense) > 1 ?
                   (t_assim_dense[end] - t_assim_dense[1]) / (length(t_assim_dense) - 1) : DT_SUB_MAX
        N_win = max(1, ceil(Int, T_EVENT_WINDOW / dt_dense))
        p_event_assim .= [maximum(p_event_assim[n:min(end, n + N_win - 1)])
                          for n in eachindex(p_event_assim)]
    end

    # -----------------------------------------------------------------------
    # Interpolate posterior from 50³ → 30³ forecast grid
    # -----------------------------------------------------------------------
    tlog("\nInterpolating posterior to forecast grid ($(N_GRID_FORECAST)³)...")
    itp_post = interpolate((x1_nodes, x2_nodes, x3_nodes), p_current, Gridded(Linear()))

    p_fc = Array{Float64}(undef, N_GRID_FORECAST, N_GRID_FORECAST, N_GRID_FORECAST)
    for k in 1:N_GRID_FORECAST, j in 1:N_GRID_FORECAST, i in 1:N_GRID_FORECAST
        c1 = clamp(x1f_nodes[i], x1_nodes[1], x1_nodes[end])
        c2 = clamp(x2f_nodes[j], x2_nodes[1], x2_nodes[end])
        c3 = clamp(x3f_nodes[k], x3_nodes[1], x3_nodes[end])
        p_fc[i, j, k] = max(itp_post(c1, c2, c3), 0.0)
    end
    dx1f = step(x1f_nodes)
    dx2f = step(x2f_nodes)
    dx3f = step(x3f_nodes)
    total_fc = sum(p_fc) * dx1f * dx2f * dx3f
    total_fc > 0 && (p_fc ./= total_fc)
    tlog("  Interpolation done. Total mass on forecast grid: $(round(total_fc, digits=6))")

    # -----------------------------------------------------------------------
    # Free forecast phase
    # -----------------------------------------------------------------------
    tlog("\n--- Forecast phase (no observations) ---")
    T_start_fc = t_obs_all[end]
    T_end_fc = future_event_times[end] + 5.0
    tlog("Forecast window: t ∈ [$(round(T_start_fc, digits=1)), $(round(T_end_fc, digits=1))]")

    t_forecast = Float64[]
    p_event_forecast = Float64[]
    mean_x1_forecast = Float64[]
    std_x1_forecast = Float64[]
    x1_true_forecast = Float64[]
    marg_x1_forecast = Vector{Vector{Float64}}()

    p_fc_next = similar(p_fc)
    t_fc_current = T_start_fc

    while t_fc_current < T_end_fc
        dt_step = min(DT_FORECAST_SUB, T_end_fc - t_fc_current)
        predict_step!(p_fc_next, p_fc, x1f_nodes, x2f_nodes, x3f_nodes,
            p_det, dt_step; abstol=1e-7, reltol=1e-7)

        t_fc_current += dt_step
        push!(t_forecast, t_fc_current)
        push!(p_event_forecast, event_probability(p_fc_next, x1f_nodes, x2f_nodes, x3f_nodes;
            threshold=X1_SLIP_THRESHOLD))

        μ_fc, σ²_fc = posterior_mean_var(p_fc_next, x1f_nodes, x2f_nodes, x3f_nodes)
        push!(mean_x1_forecast, μ_fc[1])
        push!(std_x1_forecast, sqrt(max(σ²_fc[1], 0.0)))
        push!(x1_true_forecast, x1_true_at_time(t_fc_current))
        push!(marg_x1_forecast, marginal_x1(p_fc_next, x1f_nodes, x2f_nodes, x3f_nodes))

        copy!(p_fc, p_fc_next)
    end
    tlog("Forecast complete.  $(length(t_forecast)) steps.")

    # Convert to P(earthquake in next T_EVENT_WINDOW time units) via prospective max
    if !isempty(p_event_forecast)
        N_win = max(1, ceil(Int, T_EVENT_WINDOW / DT_FORECAST_SUB))
        p_event_forecast = [maximum(p_event_forecast[i:min(end, i + N_win - 1)])
                            for i in eachindex(p_event_forecast)]
    end

    # -----------------------------------------------------------------------
    # Skill horizon (rolling-mean error to avoid phase-error spikes)
    # -----------------------------------------------------------------------
    abs_err = abs.(mean_x1_forecast .- x1_true_forecast)
    # Smooth over one event cycle (~80 t.u.) to average out phase errors
    event_cycle = length(event_times) > 1 ?
                  median(diff(event_times)) : 80.0
    n_smooth = max(1, round(Int, event_cycle / DT_FORECAST_SUB))
    smoothed_err = [mean(abs_err[max(1, i - n_smooth ÷ 2):min(end, i + n_smooth ÷ 2)])
                    for i in eachindex(abs_err)]
    skill_idx = findfirst(smoothed_err .>= σ_climate)
    T_skill_horizon = if isnothing(skill_idx)
        tlog("  Skill never lost over forecast window.")
        T_end_fc - T_start_fc   # treat as full window
    else
        lead = t_forecast[skill_idx] - T_start_fc
        tlog("  Skill horizon: $(round(lead, digits=2)) time units  ($(round(lead/lyapunov_time, digits=2)) Lyapunov times)")
        lead
    end

    # -----------------------------------------------------------------------
    # Store results for this case
    # -----------------------------------------------------------------------
    results[case_name] = (
        t_obs_all=t_obs_all,
        t_forecast=t_forecast,
        p_event_assimilation=p_event_assim,
        p_event_forecast=p_event_forecast,
        t_true_hires=t_true_hires,
        x1_true_hires=x1_true_hires,
        t_assim_dense=t_assim_dense,
        mean_x1_assim=mean_x1_assim_dense,
        std_x1_assim=std_x1_assim_dense,
        mean_x1_forecast=mean_x1_forecast,
        std_x1_forecast=std_x1_forecast,
        x1_true_assim=x1_true_assim_dense,
        x1_true_forecast=x1_true_forecast,
        x1f_nodes=collect(x1f_nodes),
        marg_x1_forecast=marg_x1_forecast,
        T_skill_horizon=T_skill_horizon,
        y_obs_all=y_obs_all,
        x_true_obs_all=x_true_obs_all,
    )
end  # end case loop

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
tlog("\n--- Saving results ---")
ode = results["ODE"]
sde = results["SDE"]

jldsave(joinpath(DATA_DIR, "event_forecast.jld2");
    # Shared
    event_times,
    future_event_times,
    t_obs_all,
    σ_climate,
    lyapunov_time,
    x1_nodes=collect(x1_nodes),
    x2_nodes=collect(x2_nodes),
    x3_nodes=collect(x3_nodes),
    x1f_nodes=collect(x1f_nodes),
    x2f_nodes=collect(x2f_nodes),
    x3f_nodes=collect(x3f_nodes),
    # ODE case
    ode_t_forecast=ode.t_forecast,
    ode_p_event_assim=ode.p_event_assimilation,
    ode_p_event_forecast=ode.p_event_forecast,
    ode_mean_x1_assim=ode.mean_x1_assim,
    ode_std_x1_assim=ode.std_x1_assim,
    ode_mean_x1_forecast=ode.mean_x1_forecast,
    ode_std_x1_forecast=ode.std_x1_forecast,
    ode_x1_true_assim=ode.x1_true_assim,
    ode_x1_true_forecast=ode.x1_true_forecast,
    ode_marg_x1_forecast=ode.marg_x1_forecast,
    ode_T_skill_horizon=ode.T_skill_horizon,
    # SDE case
    sde_t_forecast=sde.t_forecast,
    sde_p_event_assim=sde.p_event_assimilation,
    sde_p_event_forecast=sde.p_event_forecast,
    sde_mean_x1_assim=sde.mean_x1_assim,
    sde_std_x1_assim=sde.std_x1_assim,
    sde_mean_x1_forecast=sde.mean_x1_forecast,
    sde_std_x1_forecast=sde.std_x1_forecast,
    sde_x1_true_assim=sde.x1_true_assim,
    sde_x1_true_forecast=sde.x1_true_forecast,
    sde_marg_x1_forecast=sde.marg_x1_forecast,
    sde_T_skill_horizon=sde.T_skill_horizon,
)
tlog("  Saved event_forecast.jld2")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
tlog("\n--- Plotting ---")

plot_event_forecast_heatmap(
    ode.t_assim_dense, ode.t_forecast,
    event_times, future_event_times,
    ode.p_event_assimilation, ode.p_event_forecast,
    ode.mean_x1_assim, ode.std_x1_assim,
    ode.mean_x1_forecast, ode.std_x1_forecast,
    ode.x1_true_assim, ode.x1_true_forecast,
    σ_climate, ode.T_skill_horizon;
    t_assim=ode.t_assim_dense,
    t_true_hires=ode.t_true_hires, x1_true_hires=ode.x1_true_hires,
    title="ODE truth (matched)",
    outpath=joinpath(FIGURES_DIR, "figE_forecast_ode.png"),
    max_lead_time=200.0)
tlog("  Saved figE_forecast_ode.png")

plot_event_forecast_heatmap(
    sde.t_assim_dense, sde.t_forecast,
    event_times, future_event_times,
    sde.p_event_assimilation, sde.p_event_forecast,
    sde.mean_x1_assim, sde.std_x1_assim,
    sde.mean_x1_forecast, sde.std_x1_forecast,
    sde.x1_true_assim, sde.x1_true_forecast,
    σ_climate, sde.T_skill_horizon;
    t_assim=sde.t_assim_dense,
    t_true_hires=sde.t_true_hires, x1_true_hires=sde.x1_true_hires,
    title="SDE truth (mismatched)",
    outpath=joinpath(FIGURES_DIR, "figE_forecast_sde.png"),
    max_lead_time=200.0)
tlog("  Saved figE_forecast_sde.png")

plot_event_forecast_comparison(
    ode, sde, event_times, future_event_times, σ_climate;
    outpath=joinpath(FIGURES_DIR, "figE_forecast_comparison.png"),
    max_lead_time=max(ode.T_skill_horizon, sde.T_skill_horizon))
tlog("  Saved figE_forecast_comparison.png")

plot_forecast_skill_horizon(
    ode.T_skill_horizon, sde.T_skill_horizon, lyapunov_time;
    outpath=joinpath(FIGURES_DIR, "figE_forecast_skill_horizon.png"))
tlog("  Saved figE_forecast_skill_horizon.png")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
tlog("\n=== Event forecasting complete ===")
tlog("  ODE skill horizon: $(round(ode.T_skill_horizon, digits=2)) time units  " *
     "($(round(ode.T_skill_horizon / lyapunov_time, digits=2)) τ_L)")
tlog("  SDE skill horizon: $(round(sde.T_skill_horizon, digits=2)) time units  " *
     "($(round(sde.T_skill_horizon / lyapunov_time, digits=2)) τ_L)")
tlog("  Ratio SDE/ODE: $(round(sde.T_skill_horizon / max(ode.T_skill_horizon, 0.01), digits=2))")
close(_log_io)
