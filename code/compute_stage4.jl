"""
Standalone re-run of Stage 4 (Event-based Bayesian forecasting) only.
Reads deterministic.jld2, writes event_forecast.jld2.

Usage:  julia --project --threads=auto compute_stage4.jl
"""

using DifferentialEquations, StochasticDiffEq
using Interpolations
using JLD2, Statistics, LinearAlgebra, Random, Dates
using ProgressMeter

include("src/SpringSlider.jl")
using .SpringSlider
include("params.jl")

const DATA_DIR = joinpath(@__DIR__, "data")

tlog(args...) = println(args...)

tlog("=== Stage 4: Event Forecasting ===")
tlog("Started: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))")
tlog("N_FORECAST = $N_FORECAST  (→ plots up to ~2× previous horizon)")

# ── Load deterministic data ──────────────────────────────────────────────────
d_det = jldopen(joinpath(DATA_DIR, "deterministic.jld2"), "r")
t_det = d_det["t"]
x_det = d_det["x"]       # 3 × n_steps
λ     = d_det["λ"]       # Lyapunov spectrum
close(d_det)

λ_sorted = sort(λ; rev=true)
τ_L = 1 / λ_sorted[1]
p_det_fc = make_params()
dt_det = t_det[2] - t_det[1]

# ── Detect stick-slip events ─────────────────────────────────────────────────
tlog("\n  Detecting stick-slip events...")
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
    error("Not enough events: found $(length(event_peak_indices)), need $(N_EVENTS + N_FORECAST)")
end

min_start_idx = WARMUP_IDX + round(Int, (N_OBS_PER_EVENT ÷ 2) * DT_BURST / dt_det) + 10
first_usable = findfirst(idx -> idx > min_start_idx, event_peak_indices)
isnothing(first_usable) && error("No events after the warm-up window")
event_peak_indices = event_peak_indices[first_usable:first_usable+N_EVENTS+N_FORECAST-1]

event_times = t_det[event_peak_indices[1:N_EVENTS]]
future_event_times = t_det[event_peak_indices[N_EVENTS+1:end]]
tlog("  Assimilation events: $(N_EVENTS),  forecast events: $(N_FORECAST)")

t_assim_start = event_times[1] - DT_BURST
t_assim_end   = event_times[end] + 15.0
t_obs_all     = collect(t_assim_start:DT_OBS_REGULAR:t_assim_end)
n_obs_total   = length(t_obs_all)
tlog("  Total observations: $n_obs_total (Δt = $DT_OBS_REGULAR)")

traj_full_fc = x_det'
x1n_fc, x2n_fc, x3n_fc, _ = make_grid(traj_full_fc; n_per_axis=N_GRID,        margin=GRID_MARGIN)
x1f_fc, x2f_fc, x3f_fc, _ = make_grid(traj_full_fc; n_per_axis=N_GRID_COARSE, margin=GRID_MARGIN)

σ_climate    = std(x_det[1, WARMUP_IDX:end])
lyapunov_time = τ_L
tlog("  σ_climate = $(round(σ_climate, digits=4)),  τ_L = $(round(lyapunov_time, digits=3))")

results_fc = Dict{String,Any}()

for (case_name, truth_mode) in [("ODE", :det), ("SDE", :sde), ("SDE_x23", :sde_x23)]
    tlog("\n  ── Case: $case_name truth ──")

    t_start_sim    = t_obs_all[1] - DT_BURST
    T_forecast_end = future_event_times[end] + 5.0

    if truth_mode == :det
        x_true_at_time  = t -> x_det[:, nearest_idx(t_det, t)]
        x1_true_at_time = t -> x_det[1, nearest_idx(t_det, t)]
    elseif truth_mode == :sde
        p_sde_fc  = make_params(; σ=σ_SDE, ν=ν_RAD)
        u0_sde_fc = x_det[:, nearest_idx(t_det, t_start_sim)]
        rng_sde_fc = Random.MersenneTwister(RNG_SEED_EVENT_FC)
        prob_sde_fc = SDEProblem(ode!, sde_diffusion!, u0_sde_fc,
            (t_start_sim, T_forecast_end + 5.0), p_sde_fc;
            noise_rate_prototype=zeros(3))
        sol_sde_fc = solve(prob_sde_fc, EulerHeun(); dt=DT_SDE_BAYES,
            saveat=DT_SAVE, verbose=false, rng=rng_sde_fc)
        tlog("    SDE solved: $(length(sol_sde_fc.t)) steps")
        t_sde_fc  = sol_sde_fc.t
        x_sde_fc  = hcat(sol_sde_fc.u...)
        x_true_at_time  = t -> x_sde_fc[:, nearest_idx(t_sde_fc, t)]
        x1_true_at_time = t -> x_sde_fc[1, nearest_idx(t_sde_fc, t)]
    else  # :sde_x23
        p_sde_x23_fc  = make_params(; σ=σ_SDE_X23, ν=ν_RAD)
        u0_sde_x23_fc = x_det[:, nearest_idx(t_det, t_start_sim)]
        rng_sde_x23_fc = Random.MersenneTwister(RNG_SEED_BAYES_SDE_X23)
        prob_sde_x23_fc = SDEProblem(ode!, sde_diffusion_x23!, u0_sde_x23_fc,
            (t_start_sim, T_forecast_end + 5.0), p_sde_x23_fc;
            noise_rate_prototype=zeros(3))
        sol_sde_x23_fc = solve(prob_sde_x23_fc, EulerHeun(); dt=DT_SDE_BAYES,
            saveat=DT_SAVE, verbose=false, rng=rng_sde_x23_fc)
        tlog("    SDE(x₂x₃) solved: $(length(sol_sde_x23_fc.t)) steps")
        t_sde_fc  = sol_sde_x23_fc.t
        x_sde_fc  = hcat(sol_sde_x23_fc.u...)
        x_true_at_time  = t -> x_sde_fc[:, nearest_idx(t_sde_fc, t)]
        x1_true_at_time = t -> x_sde_fc[1, nearest_idx(t_sde_fc, t)]
    end

    _t_hi   = truth_mode == :det ? t_det : t_sde_fc
    _x1_hi  = truth_mode == :det ? x_det[1, :] : x_sde_fc[1, :]
    _mask_hi = (_t_hi .>= t_obs_all[1] - DT_BURST) .& (_t_hi .<= T_forecast_end)
    t_true_hires  = _t_hi[_mask_hi]
    x1_true_hires = _x1_hi[_mask_hi]

    rng_obs_fc = Random.MersenneTwister(RNG_SEED_EVENT_OBS +
        (truth_mode == :sde ? 1 : truth_mode == :sde_x23 ? 2 : 0))
    x_true_obs_all = hcat([x_true_at_time(t) for t in t_obs_all]...)
    y_obs_all      = x_true_obs_all[1, :] .+ σ_OBS .* randn(rng_obs_fc, n_obs_total)

    p_prior0_fc = gaussian_prior(x1n_fc, x2n_fc, x3n_fc, [0.0, 0.0, 0.0], σ_PRIOR)

    tlog("    Assimilation phase ($n_obs_total obs)...")
    t_assim_dense        = Float64[]
    mean_x1_assim_dense  = Float64[]
    std_x1_assim_dense   = Float64[]
    x1_true_assim_dense  = Float64[]
    p_event_assim        = Float64[]
    marg_x1_assim_dense  = Vector{Vector{Float64}}()

    p_current_fc = copy(p_prior0_fc)
    p_pred_fc    = similar(p_current_fc)
    p_post_fc    = similar(p_current_fc)
    p_sub_fc     = similar(p_current_fc)
    t_prev_fc    = t_obs_all[1] - DT_BURST

    prog_assim_fc = Progress(n_obs_total, 1, "    Assimilating: ")
    for n in 1:n_obs_total
        t_n  = t_obs_all[n]
        Δt   = t_n - t_prev_fc
        nsub = max(1, ceil(Int, Δt / DT_SUB_MAX))
        dt_sub = Δt / nsub

        copy!(p_sub_fc, p_current_fc)
        for s in 1:nsub
            predict_step!(p_pred_fc, p_sub_fc, x1n_fc, x2n_fc, x3n_fc,
                p_det_fc, dt_sub; abstol=ABSTOL_DA, reltol=RELTOL_DA)
            t_sub = t_prev_fc + s * dt_sub
            μ_sub, σ²_sub = posterior_mean_var(p_pred_fc, x1n_fc, x2n_fc, x3n_fc)
            push!(t_assim_dense,       t_sub)
            push!(mean_x1_assim_dense, μ_sub[1])
            push!(std_x1_assim_dense,  sqrt(max(σ²_sub[1], 0.0)))
            push!(x1_true_assim_dense, x1_true_at_time(t_sub))
            push!(p_event_assim,       event_probability(p_pred_fc, x1n_fc, x2n_fc, x3n_fc;
                threshold=X1_SLIP_THRESHOLD))
            push!(marg_x1_assim_dense, marginal_x1(p_pred_fc, x1n_fc, x2n_fc, x3n_fc))
            copy!(p_sub_fc, p_pred_fc)
        end

        collapsed = maximum(p_pred_fc) < 1e-30
        if collapsed
            println("    WARNING: density collapsed at obs $n — reinitialising")
            copy!(p_pred_fc, p_prior0_fc)
        end

        analysis_step!(p_post_fc, p_pred_fc, x1n_fc, x2n_fc, x3n_fc, y_obs_all[n], σ_OBS)

        μ_po, σ²_po = posterior_mean_var(p_post_fc, x1n_fc, x2n_fc, x3n_fc)
        mean_x1_assim_dense[end] = μ_po[1]
        std_x1_assim_dense[end]  = sqrt(max(σ²_po[1], 0.0))
        p_event_assim[end]       = event_probability(p_post_fc, x1n_fc, x2n_fc, x3n_fc;
            threshold=X1_SLIP_THRESHOLD)
        marg_x1_assim_dense[end] = marginal_x1(p_post_fc, x1n_fc, x2n_fc, x3n_fc)

        p_current_fc = copy(p_post_fc)
        t_prev_fc    = t_n
        next!(prog_assim_fc; showvalues=[(:obs, "$n/$n_obs_total"), (:μ_post, round(μ_po[1], digits=3))])
    end
    tlog("    Assimilation complete.")

    let dt_dense = length(t_assim_dense) > 1 ?
                   (t_assim_dense[end] - t_assim_dense[1]) / (length(t_assim_dense) - 1) : DT_SUB_MAX
        N_win = max(1, ceil(Int, T_EVENT_WINDOW / dt_dense))
        p_event_assim .= [maximum(p_event_assim[n:min(end, n + N_win - 1)])
                          for n in eachindex(p_event_assim)]
    end

    tlog("    Interpolating to forecast grid ($(N_GRID_COARSE)³)...")
    itp_post = interpolate((x1n_fc, x2n_fc, x3n_fc), p_current_fc, Gridded(Linear()))
    p_fc = Array{Float64}(undef, N_GRID_COARSE, N_GRID_COARSE, N_GRID_COARSE)
    for k in 1:N_GRID_COARSE, j in 1:N_GRID_COARSE, i in 1:N_GRID_COARSE
        c1 = clamp(x1f_fc[i], x1n_fc[1], x1n_fc[end])
        c2 = clamp(x2f_fc[j], x2n_fc[1], x2n_fc[end])
        c3 = clamp(x3f_fc[k], x3n_fc[1], x3n_fc[end])
        p_fc[i, j, k] = max(itp_post(c1, c2, c3), 0.0)
    end
    total_fc = sum(p_fc) * step(x1f_fc) * step(x2f_fc) * step(x3f_fc)
    total_fc > 0 && (p_fc ./= total_fc)

    tlog("    Free forecast phase...")
    T_start_fc = t_obs_all[end]
    T_end_fc   = future_event_times[end] + 5.0

    t_forecast        = Float64[]
    p_event_forecast  = Float64[]
    mean_x1_forecast  = Float64[]
    std_x1_forecast   = Float64[]
    x1_true_forecast  = Float64[]
    marg_x1_forecast  = Vector{Vector{Float64}}()

    p_fc_next      = similar(p_fc)
    t_fc_current   = T_start_fc
    n_steps_fc     = ceil(Int, (T_end_fc - T_start_fc) / DT_FORECAST_SUB)
    prog_fc        = Progress(n_steps_fc, 1, "    Forecasting: ")

    while t_fc_current < T_end_fc
        dt_step = min(DT_FORECAST_SUB, T_end_fc - t_fc_current)
        predict_step!(p_fc_next, p_fc, x1f_fc, x2f_fc, x3f_fc,
            p_det_fc, dt_step; abstol=ABSTOL_FC, reltol=RELTOL_FC)
        t_fc_current += dt_step
        next!(prog_fc)
        push!(t_forecast,       t_fc_current)
        push!(p_event_forecast, event_probability(p_fc_next, x1f_fc, x2f_fc, x3f_fc;
            threshold=X1_SLIP_THRESHOLD))
        μ_fc, σ²_fc = posterior_mean_var(p_fc_next, x1f_fc, x2f_fc, x3f_fc)
        push!(mean_x1_forecast, μ_fc[1])
        push!(std_x1_forecast,  sqrt(max(σ²_fc[1], 0.0)))
        push!(x1_true_forecast, x1_true_at_time(t_fc_current))
        push!(marg_x1_forecast, marginal_x1(p_fc_next, x1f_fc, x2f_fc, x3f_fc))
        copy!(p_fc, p_fc_next)
    end
    tlog("    Forecast complete: $(length(t_forecast)) steps.")

    if !isempty(p_event_forecast)
        N_win = max(1, ceil(Int, T_EVENT_WINDOW / DT_FORECAST_SUB))
        p_event_forecast = [maximum(p_event_forecast[i:min(end, i + N_win - 1)])
                            for i in eachindex(p_event_forecast)]
    end

    z_score    = abs.(mean_x1_forecast .- x1_true_forecast) ./ max.(std_x1_forecast, 1e-6)
    event_cycle = length(event_times) > 1 ? median(diff(event_times)) : 80.0
    n_smooth   = max(1, round(Int, (event_cycle / 4.0) / DT_FORECAST_SUB))
    smoothed_z = [mean(z_score[max(1, i - n_smooth ÷ 2):min(end, i + n_smooth ÷ 2)])
                  for i in eachindex(z_score)]
    skill_idx  = findfirst(smoothed_z .>= 1.5)
    T_skill_horizon = if isnothing(skill_idx)
        tlog("    Skill never lost.")
        T_end_fc - T_start_fc
    else
        lead = t_forecast[skill_idx] - T_start_fc
        tlog("    Skill horizon: $(round(lead, digits=2)) t.u. ($(round(lead/lyapunov_time, digits=2)) τ_L)")
        lead
    end

    in_sigma = abs.(mean_x1_forecast .- x1_true_forecast) .<= std_x1_forecast
    cumulative_coverage = cumsum(in_sigma) ./ (1:length(in_sigma))
    cov_idx = findlast(cumulative_coverage .>= 0.68)
    T_coverage = if isnothing(cov_idx)
        tlog("    Coverage horizon: never reached 68%.")
        0.0
    else
        lead = t_forecast[cov_idx] - T_start_fc
        tlog("    Coverage horizon (68%): $(round(lead, digits=2)) t.u. ($(round(lead/lyapunov_time, digits=2)) τ_L)")
        lead
    end

    T_MARG_WINDOW = 200.0
    t_assim_end_tmp   = isempty(t_assim_dense) ? 0.0 : t_assim_dense[end]
    marg_mask         = t_assim_dense .>= (t_assim_end_tmp - T_MARG_WINDOW)
    t_marg_assim      = t_assim_dense[marg_mask]
    marg_x1_assim_out = marg_x1_assim_dense[marg_mask]

    results_fc[case_name] = (
        t_obs_all=t_obs_all, t_forecast=t_forecast,
        p_event_assimilation=p_event_assim, p_event_forecast=p_event_forecast,
        t_true_hires=t_true_hires, x1_true_hires=x1_true_hires,
        t_assim_dense=t_assim_dense,
        mean_x1_assim=mean_x1_assim_dense, std_x1_assim=std_x1_assim_dense,
        mean_x1_forecast=mean_x1_forecast, std_x1_forecast=std_x1_forecast,
        x1_true_assim=x1_true_assim_dense, x1_true_forecast=x1_true_forecast,
        x1f_nodes=collect(x1f_fc), marg_x1_forecast=marg_x1_forecast,
        t_marg_assim=t_marg_assim, marg_x1_assim=marg_x1_assim_out,
        x1n_nodes=collect(x1n_fc),
        T_skill_horizon=T_skill_horizon, T_coverage=T_coverage,
        y_obs_all=y_obs_all, x_true_obs_all=x_true_obs_all,
    )
end

ode_fc    = results_fc["ODE"]
sde_fc    = results_fc["SDE"]
sde_x23_fc = results_fc["SDE_x23"]

jldsave(joinpath(DATA_DIR, "event_forecast.jld2");
    event_times, future_event_times, t_obs_all,
    σ_climate, lyapunov_time,
    x1_nodes=collect(x1n_fc), x2_nodes=collect(x2n_fc), x3_nodes=collect(x3n_fc),
    x1f_nodes=collect(x1f_fc), x2f_nodes=collect(x2f_fc), x3f_nodes=collect(x3f_fc),
    ode_t_assim_dense=ode_fc.t_assim_dense,
    ode_t_forecast=ode_fc.t_forecast,
    ode_p_event_assim=ode_fc.p_event_assimilation,
    ode_p_event_forecast=ode_fc.p_event_forecast,
    ode_mean_x1_assim=ode_fc.mean_x1_assim, ode_std_x1_assim=ode_fc.std_x1_assim,
    ode_mean_x1_forecast=ode_fc.mean_x1_forecast, ode_std_x1_forecast=ode_fc.std_x1_forecast,
    ode_x1_true_assim=ode_fc.x1_true_assim, ode_x1_true_forecast=ode_fc.x1_true_forecast,
    ode_marg_x1_forecast=ode_fc.marg_x1_forecast, ode_T_skill_horizon=ode_fc.T_skill_horizon,
    ode_T_coverage=ode_fc.T_coverage,
    ode_t_marg_assim=ode_fc.t_marg_assim, ode_marg_x1_assim=ode_fc.marg_x1_assim,
    ode_x1n_nodes=ode_fc.x1n_nodes,
    sde_t_assim_dense=sde_fc.t_assim_dense,
    sde_t_forecast=sde_fc.t_forecast,
    sde_p_event_assim=sde_fc.p_event_assimilation,
    sde_p_event_forecast=sde_fc.p_event_forecast,
    sde_mean_x1_assim=sde_fc.mean_x1_assim, sde_std_x1_assim=sde_fc.std_x1_assim,
    sde_mean_x1_forecast=sde_fc.mean_x1_forecast, sde_std_x1_forecast=sde_fc.std_x1_forecast,
    sde_x1_true_assim=sde_fc.x1_true_assim, sde_x1_true_forecast=sde_fc.x1_true_forecast,
    sde_marg_x1_forecast=sde_fc.marg_x1_forecast, sde_T_skill_horizon=sde_fc.T_skill_horizon,
    sde_T_coverage=sde_fc.T_coverage,
    sde_t_marg_assim=sde_fc.t_marg_assim, sde_marg_x1_assim=sde_fc.marg_x1_assim,
    sde_x23_t_assim_dense=sde_x23_fc.t_assim_dense,
    sde_x23_t_forecast=sde_x23_fc.t_forecast,
    sde_x23_p_event_assim=sde_x23_fc.p_event_assimilation,
    sde_x23_p_event_forecast=sde_x23_fc.p_event_forecast,
    sde_x23_mean_x1_assim=sde_x23_fc.mean_x1_assim, sde_x23_std_x1_assim=sde_x23_fc.std_x1_assim,
    sde_x23_mean_x1_forecast=sde_x23_fc.mean_x1_forecast, sde_x23_std_x1_forecast=sde_x23_fc.std_x1_forecast,
    sde_x23_x1_true_assim=sde_x23_fc.x1_true_assim, sde_x23_x1_true_forecast=sde_x23_fc.x1_true_forecast,
    sde_x23_marg_x1_forecast=sde_x23_fc.marg_x1_forecast, sde_x23_T_skill_horizon=sde_x23_fc.T_skill_horizon,
    sde_x23_T_coverage=sde_x23_fc.T_coverage,
    sde_x23_t_marg_assim=sde_x23_fc.t_marg_assim, sde_x23_marg_x1_assim=sde_x23_fc.marg_x1_assim)

tlog("\n  Saved event_forecast.jld2")
tlog("Finished: $(Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS"))")
