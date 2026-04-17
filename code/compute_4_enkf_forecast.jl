if abspath(PROGRAM_FILE) == @__FILE__
    include("compute_preamble.jl")
end

tlog("── Section 5: IEnKF Event Forecasting ──")

# Load deterministic trajectory
d = jldopen(joinpath(DATA_DIR, "deterministic.jld2"), "r")
t_det    = d["t"];
x_det    = d["x"];
λ_sorted = d["λ"];
close(d)

p_det_fc = make_params()
dt_det   = t_det[2] - t_det[1]
τ_L      = 1 / λ_sorted[1]

# ---------------------------------------------------------------------------
# Event detection
# ---------------------------------------------------------------------------
tlog("  Detecting stick-slip events...")
event_peak_indices = let
    peaks  = Int[]
    in_ev  = false
    for i in (WARMUP_IDX+1):length(t_det)-1
        if !in_ev && x_det[1, i-1] < X1_SLIP_THRESHOLD && x_det[1, i] >= X1_SLIP_THRESHOLD
            window_end  = min(i + 50, length(t_det))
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

min_start_idx  = WARMUP_IDX + round(Int, (N_OBS_PER_EVENT ÷ 2) * DT_BURST / dt_det) + 10
first_usable   = findfirst(idx -> idx > min_start_idx, event_peak_indices)
isnothing(first_usable) && error("No events after warm-up window")
event_peak_indices = event_peak_indices[first_usable:first_usable+N_EVENTS+N_FORECAST-1]

event_times        = t_det[event_peak_indices[1:N_EVENTS]]
future_event_times = t_det[event_peak_indices[N_EVENTS+1:end]]
tlog("  Assimilation events: $N_EVENTS,  forecast events: $N_FORECAST")

# Observation times: regularly spaced
t_assim_start = event_times[1] - DT_BURST
t_assim_end   = event_times[end] + 15.0
t_obs_all     = collect(t_assim_start:DT_OBS_REGULAR:t_assim_end)
n_obs_total   = length(t_obs_all)
tlog("  Total observations: $n_obs_total (Δt = $DT_OBS_REGULAR)")

σ_climate    = std(x_det[1, WARMUP_IDX:end])
lyapunov_time = τ_L
tlog("  σ_climate = $(round(σ_climate, digits=4)),  τ_L = $(round(lyapunov_time, digits=3))")

# ---------------------------------------------------------------------------
# Main loop over truth cases
# ---------------------------------------------------------------------------
results_fc = Dict{String,Any}()

for (case_name, truth_mode) in [("ODE", :det), ("SDE", :sde), ("SDE_x23", :sde_x23)]
    tlog("\n  ── Case: $case_name truth ──")

    t_start_sim    = t_obs_all[1] - DT_BURST
    T_forecast_end = future_event_times[end] + 5.0

    local x_true_at_time, x1_true_at_time, t_sde_fc, x_sde_fc
    local predict_assim_ens!, predict_fc_ens!, Q_diag_per_unit_time
    if truth_mode == :det
        Q_diag_per_unit_time = zeros(3)
        predict_assim_ens! = (dst, src, dt) -> enkf_predict!(dst, src, p_det_fc, dt)
        predict_fc_ens!    = predict_assim_ens!
        x_true_at_time  = t -> x_det[:, nearest_idx(t_det, t)]
        x1_true_at_time = t -> x_det[1, nearest_idx(t_det, t)]
    elseif truth_mode == :sde
        local p_sde_fc, u0_sde_fc, rng_sde_fc, prob_sde_fc, sol_sde_fc
        p_sde_fc  = make_params(; σ=σ_SDE, ν=ν_RAD)
        Q_diag_per_unit_time = [σ_SDE^2, 0.0, 0.0]
        predict_assim_ens! = (dst, src, dt) -> enkf_predict!(dst, src, p_det_fc, dt)
        predict_fc_ens!    = (dst, src, dt) -> enkf_predict_sde!(dst, src, p_sde_fc, dt,
                                                                   sde_diffusion!; rng=rng_enkf)
        u0_sde_fc = x_det[:, nearest_idx(t_det, t_start_sim)]
        rng_sde_fc = Random.MersenneTwister(RNG_SEED_EVENT_FC)
        prob_sde_fc = SDEProblem(ode!, sde_diffusion!, u0_sde_fc,
            (t_start_sim, T_forecast_end + 5.0), p_sde_fc;
            noise_rate_prototype=zeros(3))
        sol_sde_fc = solve(prob_sde_fc, EulerHeun(); dt=0.0005,
            saveat=0.1, verbose=false, rng=rng_sde_fc)
        t_sde_fc  = sol_sde_fc.t
        x_sde_fc  = hcat(sol_sde_fc.u...)
        tlog("    SDE solved: $(length(t_sde_fc)) steps")
        x_true_at_time  = t -> x_sde_fc[:, nearest_idx(t_sde_fc, t)]
        x1_true_at_time = t -> x_sde_fc[1, nearest_idx(t_sde_fc, t)]
    else  # :sde_x23
        local p_sde_x23_fc, u0_sde_x23_fc, rng_sde_x23_fc, prob_sde_x23_fc, sol_sde_x23_fc
        p_sde_x23_fc  = make_params(; σ=σ_SDE_X23, ν=ν_RAD)
        Q_diag_per_unit_time = [σ_SDE_X23^2, σ_SDE_X23^2, σ_SDE_X23^2]
        predict_assim_ens! = (dst, src, dt) -> enkf_predict!(dst, src, p_det_fc, dt)
        predict_fc_ens!    = (dst, src, dt) -> enkf_predict_sde!(dst, src, p_sde_x23_fc, dt,
                                                                   sde_diffusion_x23!; rng=rng_enkf)
        u0_sde_x23_fc = x_det[:, nearest_idx(t_det, t_start_sim)]
        rng_sde_x23_fc = Random.MersenneTwister(RNG_SEED_BAYES_SDE_X23)
        prob_sde_x23_fc = SDEProblem(ode!, sde_diffusion_x23!, u0_sde_x23_fc,
            (t_start_sim, T_forecast_end + 5.0), p_sde_x23_fc;
            noise_rate_prototype=zeros(3))
        sol_sde_x23_fc = solve(prob_sde_x23_fc, EulerHeun(); dt=0.0005,
            saveat=0.1, verbose=false, rng=rng_sde_x23_fc)
        t_sde_fc  = sol_sde_x23_fc.t
        x_sde_fc  = hcat(sol_sde_x23_fc.u...)
        tlog("    SDE(x₂x₃) solved: $(length(t_sde_fc)) steps")
        x_true_at_time  = t -> x_sde_fc[:, nearest_idx(t_sde_fc, t)]
        x1_true_at_time = t -> x_sde_fc[1, nearest_idx(t_sde_fc, t)]
    end

    # High-resolution true trajectory for plotting
    _t_hi  = truth_mode == :det ? t_det : t_sde_fc
    _x1_hi = truth_mode == :det ? x_det[1, :] : x_sde_fc[1, :]
    _mask  = (_t_hi .>= t_obs_all[1] - DT_BURST) .& (_t_hi .<= T_forecast_end)
    t_true_hires  = _t_hi[_mask]
    x1_true_hires = _x1_hi[_mask]

    # Noisy observations
    rng_obs = Random.MersenneTwister(RNG_SEED_EVENT_OBS + (truth_mode == :sde ? 1 : truth_mode == :sde_x23 ? 2 : 0))
    x_true_obs_all = hcat([x_true_at_time(t) for t in t_obs_all]...)
    y_obs_all      = x_true_obs_all[1, :] .+ σ_OBS .* randn(rng_obs, n_obs_total)

    # ── Sequential IEnKF assimilation ──
    tlog("    Sequential IEnKF assimilation ($n_obs_total obs)...")

    rng_enkf = Random.MersenneTwister(RNG_SEED_EVENT_FC + (truth_mode == :sde ? 10 : truth_mode == :sde_x23 ? 20 : 0))
    ens_prev = init_ensemble([0.0, 0.0, 0.0], σ_PRIOR, N_ENKF; rng=rng_enkf)

    ens_prior_step = similar(ens_prev)
    ens_post_step  = similar(ens_prev)
    ens_smooth_step = similar(ens_prev)

    t_assim_dense       = Float64[]
    mean_x1_assim_dense = Float64[]
    std_x1_assim_dense  = Float64[]
    x1_true_assim_dense = Float64[]
    p_event_assim       = Float64[]

    t_prev = t_obs_all[1] - DT_BURST

    for n in 1:n_obs_total
        dt_n   = t_obs_all[n] - t_prev
        ens_b0 = copy(ens_prev)

        # ODE predict for prior diagnostics
        predict_assim_ens!(ens_prior_step, ens_prev, dt_n)

        μ_pr, σ²_pr = ensemble_mean_var(ens_prior_step)
        push!(t_assim_dense,       t_obs_all[n])
        push!(mean_x1_assim_dense, μ_pr[1])
        push!(std_x1_assim_dense,  sqrt(max(σ²_pr[1], 0.0)))
        push!(x1_true_assim_dense, x1_true_at_time(t_obs_all[n]))
        push!(p_event_assim,       mean(ens_prior_step[1, :] .>= X1_SLIP_THRESHOLD))

        if truth_mode == :det
            q_diag_det = [1e-8, 1e-8, 1e-8]
            try
                ienkf_q_analysis!(ens_post_step, ens_smooth_step, ens_b0,
                                   y_obs_all[n], σ_OBS, p_det_fc, dt_n, q_diag_det;
                                   n_iter=N_ITER_IENKF, rng=rng_enkf, inflation=ENKF_INFLATION)
            catch e
                println("    [error] step $n: IEnKF-Q failed: $e")
                fill!(ens_post_step, NaN)
            end
        else
            # Effective Q: SDE noise σ²dt is amplified by Lyapunov dynamics over dt_n.
            λ_max = 1.0 / τ_L
            Q_amp  = (exp(2 * λ_max * dt_n) - 1) / (2 * λ_max)
            Q_diag_n = Q_diag_per_unit_time .* Q_amp
            try
                ienkf_q_analysis!(ens_post_step, ens_smooth_step, ens_b0, y_obs_all[n], σ_OBS,
                                   p_det_fc, dt_n, Q_diag_n;
                                   n_iter=N_ITER_IENKF, rng=rng_enkf, inflation=ENKF_INFLATION)
            catch e
                println("    [error] step $n: IEnKF-Q failed: $e")
                fill!(ens_post_step, NaN)
            end
        end

        if !all(isfinite, ens_post_step)
            println("    [warn] step $n: IEnKF-Q diverged, falling back to EnKF")
            enkf_analysis!(ens_post_step, ens_prior_step, y_obs_all[n], σ_OBS; 
                           rng=rng_enkf, inflation=ENKF_INFLATION)
        end

        μ_po, σ²_po = ensemble_mean_var(ens_post_step)
        mean_x1_assim_dense[end] = μ_po[1]
        std_x1_assim_dense[end]  = sqrt(max(σ²_po[1], 0.0))
        p_event_assim[end]       = mean(ens_post_step[1, :] .>= X1_SLIP_THRESHOLD)

        copy!(ens_prev, ens_post_step)
        t_prev = t_obs_all[n]
    end
    tlog("    Assimilation complete. Final mean x₁ = $(round(mean(ens_post_step[1,:]), digits=3))")

    # Rolling max P(event) over T_EVENT_WINDOW
    dt_dense = length(t_assim_dense) > 1 ?
               (t_assim_dense[end] - t_assim_dense[1]) / (length(t_assim_dense) - 1) : DT_OBS_REGULAR
    N_win = max(1, ceil(Int, T_EVENT_WINDOW / dt_dense))
    p_event_assim .= [maximum(p_event_assim[n:min(end, n + N_win - 1)])
                      for n in eachindex(p_event_assim)]

    # ── Free forecast phase ──
    tlog("    Free forecast phase...")
    T_start_fc = t_obs_all[end]
    T_end_fc   = future_event_times[end] + 5.0

    t_forecast        = Float64[]
    p_event_forecast  = Float64[]
    mean_x1_forecast  = Float64[]
    std_x1_forecast   = Float64[]
    x1_true_forecast  = Float64[]

    ens_fc_prev = copy(ens_post_step)
    ens_fc_next = similar(ens_fc_prev)
    t_fc_cur    = T_start_fc
    n_steps_fc  = ceil(Int, (T_end_fc - T_start_fc) / DT_FORECAST_SUB)

    for _ in 1:n_steps_fc
        dt_step = min(DT_FORECAST_SUB, T_end_fc - t_fc_cur)
        dt_step <= 0 && break

        predict_fc_ens!(ens_fc_next, ens_fc_prev, dt_step)
        t_fc_cur += dt_step

        μ_fc, σ²_fc = ensemble_mean_var(ens_fc_next)
        push!(t_forecast,       t_fc_cur)
        push!(mean_x1_forecast, μ_fc[1])
        push!(std_x1_forecast,  sqrt(max(σ²_fc[1], 0.0)))
        push!(x1_true_forecast, x1_true_at_time(t_fc_cur))
        push!(p_event_forecast, mean(ens_fc_next[1, :] .>= X1_SLIP_THRESHOLD))

        copy!(ens_fc_prev, ens_fc_next)
    end
    tlog("    Forecast complete: $(length(t_forecast)) steps.")

    # Rolling max P(event)
    if !isempty(p_event_forecast)
        N_win_fc = max(1, ceil(Int, T_EVENT_WINDOW / DT_FORECAST_SUB))
        p_event_forecast = [maximum(p_event_forecast[i:min(end, i + N_win_fc - 1)])
                            for i in eachindex(p_event_forecast)]
    end

    # Skill horizon (z-score threshold)
    z_score     = abs.(mean_x1_forecast .- x1_true_forecast) ./ max.(std_x1_forecast, 1e-6)
    event_cycle = length(event_times) > 1 ? median(diff(event_times)) : 80.0
    n_smooth    = max(1, round(Int, (event_cycle / 4.0) / DT_FORECAST_SUB))
    smoothed_z  = [mean(z_score[max(1, i - n_smooth ÷ 2):min(end, i + n_smooth ÷ 2)])
                   for i in eachindex(z_score)]
    skill_idx   = findfirst(smoothed_z .>= 1.5)
    T_skill_horizon = if isnothing(skill_idx)
        tlog("    Skill never lost.")
        T_end_fc - T_start_fc
    else
        lead = t_forecast[skill_idx] - T_start_fc
        tlog("    Skill horizon: $(round(lead, digits=2)) t.u. ($(round(lead/lyapunov_time, digits=2)) τ_L)")
        lead
    end

    # Coverage horizon
    in_sigma          = abs.(mean_x1_forecast .- x1_true_forecast) .<= std_x1_forecast
    cumulative_cover  = cumsum(in_sigma) ./ (1:length(in_sigma))
    cov_idx           = findlast(cumulative_cover .>= 0.68)
    T_coverage        = if isnothing(cov_idx)
        tlog("    Coverage horizon: never reached 68%.")
        0.0
    else
        lead = t_forecast[cov_idx] - T_start_fc
        tlog("    Coverage horizon (68%): $(round(lead, digits=2)) t.u. ($(round(lead/lyapunov_time, digits=2)) τ_L)")
        lead
    end

    results_fc[case_name] = (
        t_obs_all=t_obs_all, t_forecast=t_forecast,
        p_event_assimilation=p_event_assim, p_event_forecast=p_event_forecast,
        t_true_hires=t_true_hires, x1_true_hires=x1_true_hires,
        t_assim_dense=t_assim_dense,
        mean_x1_assim=mean_x1_assim_dense, std_x1_assim=std_x1_assim_dense,
        mean_x1_forecast=mean_x1_forecast, std_x1_forecast=std_x1_forecast,
        x1_true_assim=x1_true_assim_dense, x1_true_forecast=x1_true_forecast,
        T_skill_horizon=T_skill_horizon, T_coverage=T_coverage,
        y_obs_all=y_obs_all, x_true_obs_all=x_true_obs_all,
    )
end

# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------
ode_fc     = results_fc["ODE"]
sde_fc     = results_fc["SDE"]
sde_x23_fc = results_fc["SDE_x23"]

jldsave(joinpath(DATA_DIR, "enkf_event_forecast.jld2");
    event_times, future_event_times, t_obs_all,
    σ_climate, lyapunov_time,
    ode_t_assim_dense=ode_fc.t_assim_dense,
    ode_t_forecast=ode_fc.t_forecast,
    ode_p_event_assim=ode_fc.p_event_assimilation,
    ode_p_event_forecast=ode_fc.p_event_forecast,
    ode_mean_x1_assim=ode_fc.mean_x1_assim, ode_std_x1_assim=ode_fc.std_x1_assim,
    ode_mean_x1_forecast=ode_fc.mean_x1_forecast, ode_std_x1_forecast=ode_fc.std_x1_forecast,
    ode_x1_true_assim=ode_fc.x1_true_assim, ode_x1_true_forecast=ode_fc.x1_true_forecast,
    ode_T_skill_horizon=ode_fc.T_skill_horizon, ode_T_coverage=ode_fc.T_coverage,
    sde_t_assim_dense=sde_fc.t_assim_dense,
    sde_t_forecast=sde_fc.t_forecast,
    sde_p_event_assim=sde_fc.p_event_assimilation,
    sde_p_event_forecast=sde_fc.p_event_forecast,
    sde_mean_x1_assim=sde_fc.mean_x1_assim, sde_std_x1_assim=sde_fc.std_x1_assim,
    sde_mean_x1_forecast=sde_fc.mean_x1_forecast, sde_std_x1_forecast=sde_fc.std_x1_forecast,
    sde_x1_true_assim=sde_fc.x1_true_assim, sde_x1_true_forecast=sde_fc.x1_true_forecast,
    sde_T_skill_horizon=sde_fc.T_skill_horizon, sde_T_coverage=sde_fc.T_coverage,
    sde_x23_t_assim_dense=sde_x23_fc.t_assim_dense,
    sde_x23_t_forecast=sde_x23_fc.t_forecast,
    sde_x23_p_event_assim=sde_x23_fc.p_event_assimilation,
    sde_x23_p_event_forecast=sde_x23_fc.p_event_forecast,
    sde_x23_mean_x1_assim=sde_x23_fc.mean_x1_assim, sde_x23_std_x1_assim=sde_x23_fc.std_x1_assim,
    sde_x23_mean_x1_forecast=sde_x23_fc.mean_x1_forecast, sde_x23_std_x1_forecast=sde_x23_fc.std_x1_forecast,
    sde_x23_x1_true_assim=sde_x23_fc.x1_true_assim, sde_x23_x1_true_forecast=sde_x23_fc.x1_true_forecast,
    sde_x23_T_skill_horizon=sde_x23_fc.T_skill_horizon, sde_x23_T_coverage=sde_x23_fc.T_coverage)
tlog("  Saved enkf_event_forecast.jld2")
tlog("\n  ODE T★ = $(round(ode_fc.T_skill_horizon, digits=1)) t.u. ($(round(ode_fc.T_skill_horizon/lyapunov_time, digits=2)) τ_L)")
tlog("  SDE T★ = $(round(sde_fc.T_skill_horizon, digits=1)) t.u. ($(round(sde_fc.T_skill_horizon/lyapunov_time, digits=2)) τ_L)")
tlog("  SDE_x23 T★ = $(round(sde_x23_fc.T_skill_horizon, digits=1)) t.u. ($(round(sde_x23_fc.T_skill_horizon/lyapunov_time, digits=2)) τ_L)")
