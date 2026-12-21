if abspath(PROGRAM_FILE) == @__FILE__
    include("compute_preamble.jl")
end

tlog("── Section 8: IEnKF Interval Sensitivity ──")

# Load deterministic trajectory
d = jldopen(joinpath(DATA_DIR, "deterministic.jld2"), "r")
t_det = d["t"];
x_det = d["x"];
λ_sorted = d["λ"];
close(d)

p = make_params()
dt_det = t_det[2] - t_det[1]
τ_L    = 1 / λ_sorted[1]

tlog("  τ_L = $(round(τ_L, digits=2))")
tlog("  Δt_obs values: $DT_OBS_VALUES")
tlog("  Ensemble size: $N_ENKF  iterations: $N_ITER_IENKF  inflation: $ENKF_INFLATION")

# Slip detection for observation window
slip_search_is   = findfirst(x_det[1, WARMUP_IDX:end] .>= X1_SLIP_THRESHOLD)
largest_stride   = round(Int, maximum(DT_OBS_VALUES) / dt_det)
T_START_IDX_IS   = if !isnothing(slip_search_is)
    max(1, slip_search_is + WARMUP_IDX - 1 - 3 * largest_stride)
else
    500
end
tlog("  T_START_IDX = $T_START_IDX_IS (t = $(round(t_det[T_START_IDX_IS], digits=1)))")

max_end_idx = T_START_IDX_IS + largest_stride * N_OBS_IS
@assert max_end_idx <= length(t_det) "Trajectory too short for requested N_OBS × max(DT_OBS)"

# Result containers
n_vals = length(DT_OBS_VALUES)
enkf_rmse  = fill(NaN, n_vals)
enkf_spread = fill(NaN, n_vals)
enkf_zstd  = fill(NaN, n_vals)
enkf_skill = fill(NaN, n_vals)

for (idt, dt_obs) in enumerate(DT_OBS_VALUES)
    tlog("\n  ━━━ dt_obs = $dt_obs  ($(round(dt_obs/τ_L, sigdigits=3)) τ_L) ━━━")

    stride_is    = round(Int, dt_obs / dt_det)
    obs_indices  = T_START_IDX_IS .+ stride_is .* (0:N_OBS_IS)
    x_true_obs   = x_det[:, obs_indices[2:end]]
    t_obs        = t_det[obs_indices[2:end]]
    t_start      = t_det[obs_indices[1]]

    rng_obs = Random.MersenneTwister(RNG_SEED_INTERVAL_OBS_BASE + idt)
    y_obs   = x_true_obs[1, :] .+ σ_OBS .* randn(rng_obs, N_OBS_IS)

    # IEnKF filter
    rng_ens  = Random.MersenneTwister(RNG_SEED_INTERVAL_OBS_BASE + idt + 1000)
    ens      = init_ensemble([0.0, 0.0, 0.0], σ_PRIOR, N_ENKF; rng=rng_ens)
    ens_prev = copy(ens)
    ens_prior_step = similar(ens)
    ens_post = similar(ens)
    ens_smooth = similar(ens)

    e_mean_x1 = Float64[]
    e_std_x1  = Float64[]
    e_skill   = Float64[]
    e_z       = Float64[]

    t_prev = t_start
    q_diag_det = [1e-8, 1e-8, 1e-8]

    for n in 1:N_OBS_IS
        dt_n     = t_obs[n] - t_prev
        ens_b0   = copy(ens_prev)

        enkf_predict!(ens_prior_step, ens_prev, p, dt_n)

        try
            ienkf_q_analysis!(ens_post, ens_smooth, ens_prior_step, y_obs[n], σ_OBS,
                               p, dt_n, q_diag_det;
                               n_iter=N_ITER_IENKF, rng=rng_ens, inflation=ENKF_INFLATION)
        catch e
            tlog("    [error] step $n: IEnKF-Q failed: $e")
            fill!(ens_post, NaN)
        end

        if !all(isfinite, ens_post)
            tlog("    [warn] step $n: IEnKF-Q diverged, falling back to EnKF")
            enkf_analysis!(ens_post, ens_prior_step, y_obs[n], σ_OBS; 
                           rng=rng_ens, inflation=ENKF_INFLATION)
        end

        μ_po, σ²_po = ensemble_mean_var(ens_post)
        push!(e_mean_x1, μ_po[1])
        push!(e_std_x1,  sqrt(max(σ²_po[1], 1e-30)))
        push!(e_skill,   ensemble_quantile_skill(x_true_obs[:, n], ens_post))
        push!(e_z,       ensemble_zscore(x_true_obs[:, n], ens_post))

        copy!(ens_prev, ens_post)
        t_prev = t_obs[n]
    end

    z_vec = (x_true_obs[1, :] .- e_mean_x1) ./ e_std_x1
    enkf_rmse[idt]  = sqrt(mean((e_mean_x1 .- x_true_obs[1, :]) .^ 2))
    enkf_spread[idt] = mean(e_std_x1)
    enkf_zstd[idt]  = std(z_vec)
    enkf_skill[idt] = mean(e_skill)
    tlog("    [IEnKF] RMSE=$(round(enkf_rmse[idt],digits=4))  spread=$(round(enkf_spread[idt],digits=4))  z-std=$(round(enkf_zstd[idt],digits=4))")
end

jldsave(joinpath(DATA_DIR, "enkf_interval_sensitivity.jld2");
    dt_obs_values=DT_OBS_VALUES, tau_L=τ_L,
    enkf_rmse, enkf_spread, enkf_zstd, enkf_skill)
tlog("  Saved enkf_interval_sensitivity.jld2")

tlog("\n── Interval Sensitivity Summary ──")
tlog("  dt_obs  dt/τL     IEnKF RMSE   IEnKF spread  IEnKF z-std")
for (idt, dt_obs) in enumerate(DT_OBS_VALUES)
    ratio = round(dt_obs / τ_L, sigdigits=3)
    rm = isnan(enkf_rmse[idt])   ? "  NaN    " : lpad(round(enkf_rmse[idt],   digits=4), 9)
    sp = isnan(enkf_spread[idt]) ? "  NaN    " : lpad(round(enkf_spread[idt], digits=4), 9)
    zs = isnan(enkf_zstd[idt])   ? "  NaN    " : lpad(round(enkf_zstd[idt],   digits=4), 9)
    tlog("  $dt_obs\t$ratio\t$rm\t$sp\t$zs")
end
