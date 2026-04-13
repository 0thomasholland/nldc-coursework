
# ---------------------------------------------------------------------------
# Iterative Ensemble Kalman Filter (IEnKF)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Ensemble initialisation
# ---------------------------------------------------------------------------

"""
    init_ensemble(μ, σ_prior, N; rng) -> Matrix{Float64}  # 3×N

Draw N members from N(μ, σ_prior² I₃).
"""
function init_ensemble(μ::Vector{Float64}, σ_prior::Float64, N::Int;
                       rng=Random.GLOBAL_RNG)
    return μ .+ σ_prior .* randn(rng, 3, N)
end

# ---------------------------------------------------------------------------
# Predict step: forward-propagate each ensemble member
# ---------------------------------------------------------------------------

"""
    enkf_predict!(ens_new, ens, p_sys, dt_obs; abstol, reltol)

Forward-propagate each column of `ens` (3×N) through the ODE for `dt_obs`
time units. Writes result into `ens_new` in-place.
Uses Threads.@threads for parallelism. Solver: Vern9, save_everystep=false.
"""
function enkf_predict!(ens_new::Matrix{Float64}, ens::Matrix{Float64},
                       p_sys::SpringSliderParams, dt_obs::Float64;
                       abstol=1e-8, reltol=1e-8)
    N = size(ens, 2)
    prob = ODEProblem(ode!, ens[:, 1], (0.0, dt_obs), p_sys)
    Threads.@threads for i in 1:N
        u0_i = ens[:, i]
        prob_i = remake(prob; u0=u0_i)
        sol = solve(prob_i, Vern9();
                    abstol=abstol, reltol=reltol,
                    save_everystep=false, verbose=false)
        ens_new[:, i] = sol.u[end]
    end
    return nothing
end

# ---------------------------------------------------------------------------
# SDE predict step: forward-propagate each member as an SDE trajectory
# ---------------------------------------------------------------------------

"""
    enkf_predict_sde!(ens_new, ens, p_sys, dt_obs, diffusion_fn; dt_inner, rng)

Forward-propagate each column of `ens` (3×N) through the SDE for `dt_obs` time
units. `diffusion_fn` is the in-place diffusion coefficient function
(e.g. `sde_diffusion!` or `sde_diffusion_x23!`). Each member gets its own RNG
to allow safe Threads.@threads parallelism. Solver: EulerHeun.
"""
function enkf_predict_sde!(ens_new::Matrix{Float64}, ens::Matrix{Float64},
                           p_sys::SpringSliderParams, dt_obs::Float64,
                           diffusion_fn;
                           dt_inner::Float64=0.0005,
                           rng=Random.GLOBAL_RNG)
    N = size(ens, 2)
    rngs = [Random.MersenneTwister(rand(rng, UInt32)) for _ in 1:N]
    prob0 = SDEProblem(ode!, diffusion_fn, ens[:, 1], (0.0, dt_obs), p_sys;
                       noise_rate_prototype=zeros(3))
    prob_ode = ODEProblem(ode!, ens[:, 1], (0.0, dt_obs), p_sys)
    Threads.@threads for i in 1:N
        prob_i = remake(prob0; u0=ens[:, i])
        sol = solve(prob_i, EulerHeun(); dt=dt_inner,
                    save_everystep=false, verbose=false, rng=rngs[i])
        u_end = sol.u[end]
        if any(!isfinite, u_end)
            # SDE member diverged — fall back to ODE propagation for this member
            prob_ode_i = remake(prob_ode; u0=ens[:, i])
            sol_ode = solve(prob_ode_i, Vern9();
                            abstol=1e-8, reltol=1e-8,
                            save_everystep=false, verbose=false)
            ens_new[:, i] = sol_ode.u[end]
        else
            ens_new[:, i] = u_end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Analysis step: perturbed-observations EnKF
# ---------------------------------------------------------------------------

"""
    enkf_analysis!(ens_post, ens_prior, y_obs, σ_obs; rng, inflation)

Perturbed-observations EnKF update for scalar observation of x₁ (H = [1,0,0]).

    K = P_f[:,1] / (P_f[1,1] + σ_obs²)
    ens_post[:,i] = ens_prior[:,i] + K*(y_obs + ε_i - ens_prior[1,i])

where ε_i ~ N(0, σ_obs²) and P_f = inflation * A*A'/(N-1).
"""
function enkf_analysis!(ens_post::Matrix{Float64}, ens_prior::Matrix{Float64},
                        y_obs::Float64, σ_obs::Float64;
                        rng=Random.GLOBAL_RNG, inflation::Float64=1.0)
    N = size(ens_prior, 2)
    μ = vec(mean(ens_prior, dims=2))
    A = ens_prior .- μ                       # 3×N anomalies
    P_f = inflation * (A * A') ./ (N - 1)   # 3×3 sample covariance
    HPH = P_f[1, 1]
    K = P_f[:, 1] ./ (HPH + σ_obs^2)       # 3-vector Kalman gain
    ε = σ_obs .* randn(rng, N)
    for i in 1:N
        innov = y_obs + ε[i] - ens_prior[1, i]
        ens_post[:, i] = ens_prior[:, i] .+ K .* innov
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Iterative analysis step: Gauss-Newton re-linearisation
# ---------------------------------------------------------------------------

"""
    ienkf_analysis!(ens_post, ens_prior, ens_prior0, y_obs, σ_obs,
                    p_sys, dt_obs; n_iter, rng, inflation, abstol, reltol)

Iterative EnKF analysis. `ens_prior0` is the ensemble at the START of the
current dt_obs window (saved before the predict step).

For each iteration:
  1. EnKF analysis: ens_post ← enkf_analysis(ens_b, y_obs, σ_obs)
  2. Compute backward gain G = C_{b0,b} * inv(P_b) using cross-covariance
  3. Shift ens_b0 toward updated mean, preserving perturbation structure
  4. Re-propagate ens_b0_shifted forward to get new ens_b

n_iter=1 recovers the standard EnKF.
"""
function ienkf_analysis!(ens_post::Matrix{Float64},
                         ens_prior::Matrix{Float64},
                         ens_prior0::Matrix{Float64},
                         y_obs::Float64, σ_obs::Float64,
                         p_sys::SpringSliderParams, dt_obs::Float64;
                         n_iter::Int=3,
                         rng=Random.GLOBAL_RNG,
                         inflation::Float64=1.0,
                         abstol=1e-8, reltol=1e-8)
    N = size(ens_prior, 2)
    ens_b  = copy(ens_prior)
    ens_b0 = copy(ens_prior0)
    ens_new = similar(ens_prior)

    for iter in 1:n_iter
        enkf_analysis!(ens_post, ens_b, y_obs, σ_obs; rng=rng, inflation=inflation)
        iter == n_iter && break

        # Re-linearise: map analysis increment back to t-dt via backward gain
        μ_b  = vec(mean(ens_b,   dims=2))
        μ_a  = vec(mean(ens_post, dims=2))
        μ_b0 = vec(mean(ens_b0,  dims=2))

        A_b  = (ens_b  .- μ_b)  ./ sqrt(N - 1)   # 3×N normalised anomalies
        A_b0 = (ens_b0 .- μ_b0) ./ sqrt(N - 1)

        P_b   = inflation .* (A_b  * A_b')    # 3×3 forecast covariance
        C_b0b =               A_b0 * A_b'     # 3×3 cross-covariance

        # Backward gain G = C_{b0,b} * inv(P_b); regularise P_b
        G = C_b0b * inv(P_b + 1e-10 * I(3))

        # Shift starting ensemble mean, preserve perturbations
        μ_b0_new = μ_b0 + G * (μ_a - μ_b)
        A_b0_orig = ens_b0 .- μ_b0                # original perturbations (3×N)
        ens_b0 = A_b0_orig .+ μ_b0_new

        # Re-propagate
        enkf_predict!(ens_new, ens_b0, p_sys, dt_obs; abstol=abstol, reltol=reltol)
        ens_b = ens_new
    end

    return nothing
end

# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

"""
    ensemble_mean_var(ens) -> (mean::Vector, var::Vector)

Return (mean, variance) vectors of length 3 from a 3×N ensemble.
"""
function ensemble_mean_var(ens::Matrix{Float64})
    μ = vec(mean(ens, dims=2))
    σ² = vec(var(ens, dims=2))
    return μ, σ²
end

"""
    ensemble_zscore(x_true, ens) -> Float64

Standardised error for x₁: (x_true[1] - mean(ens[1,:])) / std(ens[1,:]).
"""
function ensemble_zscore(x_true::Vector{Float64}, ens::Matrix{Float64})
    μ1 = mean(ens[1, :])
    σ1 = std(ens[1, :])
    return σ1 > 0 ? (x_true[1] - μ1) / σ1 : 0.0
end

"""
    ensemble_quantile_skill(x_true, ens) -> Float64

Fraction of ensemble members with x₁ < x_true[1]. PIT equivalent of
true_state_quantile() for grid filters. Returns value in [0,1].
"""
function ensemble_quantile_skill(x_true::Vector{Float64}, ens::Matrix{Float64})
    return mean(ens[1, :] .< x_true[1])
end

"""
    ensemble_rmse(x_true_mat, ens_mean_hist) -> Float64

RMSE of ensemble mean against true state over all analysis steps.
x_true_mat is 3×N_OBS, ens_mean_hist is 3×N_OBS.
"""
function ensemble_rmse(x_true_mat::Matrix{Float64}, ens_mean_hist::Matrix{Float64})
    return sqrt(mean((ens_mean_hist[1, :] .- x_true_mat[1, :]) .^ 2))
end

"""
    ensemble_spread(ens_std_hist) -> Float64

Mean spread = mean of std(ens[1,:]) over all analysis steps.
ens_std_hist is 3×N_OBS; returns mean of row 1.
"""
function ensemble_spread(ens_std_hist::Matrix{Float64})
    return mean(ens_std_hist[1, :])
end

# ---------------------------------------------------------------------------
# Ensemble RTS smoother (backward pass)
# ---------------------------------------------------------------------------

"""
    ensemble_smoother(ens_f_hist, ens_p_hist) -> Vector{Matrix{Float64}}

Ensemble RTS smoother backward pass.

`ens_f_hist[n]` = filter posterior ensemble at step n (3×N).
`ens_p_hist[n]` = forecast prior ensemble at step n (3×N).
Both have length N_OBS.

RTS in ensemble form (n going backward from N_OBS-1 to 1):
    C_n   = cov(ens_f[n], ens_p[n+1])    3×3 cross-covariance
    G_n   = C_n * inv(P_p[n+1])           smoother gain
    ens_s[n] = ens_f[n] + G_n * (ens_s[n+1] - ens_p[n+1])   (member-wise)

Returns ens_s_hist of length N_OBS.
"""
function ensemble_smoother(ens_f_hist::Vector{Matrix{Float64}},
                            ens_p_hist::Vector{Matrix{Float64}})
    N_OBS = length(ens_f_hist)
    @assert length(ens_p_hist) == N_OBS "ens_f_hist and ens_p_hist must have same length"
    N = size(ens_f_hist[1], 2)

    ens_s_hist = similar(ens_f_hist)
    ens_s_hist[N_OBS] = copy(ens_f_hist[N_OBS])

    for n in (N_OBS - 1):-1:1
        μ_f_n  = vec(mean(ens_f_hist[n],   dims=2))
        μ_p_n1 = vec(mean(ens_p_hist[n+1], dims=2))
        μ_s_n1 = vec(mean(ens_s_hist[n+1], dims=2))

        A_f_n  = (ens_f_hist[n]   .- μ_f_n)  ./ sqrt(N - 1)
        A_p_n1 = (ens_p_hist[n+1] .- μ_p_n1) ./ sqrt(N - 1)

        P_p_n1 = A_p_n1 * A_p_n1'                     # 3×3
        C_n    = A_f_n  * A_p_n1'                     # 3×3 cross-covariance
        G_n    = C_n * inv(P_p_n1 + 1e-10 * I(3))     # smoother gain

        # Member-wise smoother update
        ens_s_hist[n] = ens_f_hist[n] .+
            G_n * (ens_s_hist[n+1] .- μ_s_n1 .+ (μ_s_n1 .- μ_p_n1) .-
                   (ens_p_hist[n+1] .- μ_p_n1))
    end

    return ens_s_hist
end

# ---------------------------------------------------------------------------
# Full assimilation runner
# ---------------------------------------------------------------------------

"""
    run_enkf(t_obs, y_obs, x_true_obs, t_start, p_sys;
             N, DT_OBS, σ_obs, σ_prior, n_iter, inflation, rng_seed, log_fn)
    -> NamedTuple

Full IEnKF cycle: initialise → predict/analyse loop → ensemble RTS smoother.
Field names match run_assimilation() where applicable for drop-in plot reuse.
"""
function run_enkf(t_obs::Vector{Float64}, y_obs::Vector{Float64},
                  x_true_obs::Matrix{Float64}, t_start::Float64,
                  p_sys::SpringSliderParams;
                  N::Int=200, DT_OBS::Float64=4.0,
                  σ_obs::Float64=0.05, σ_prior::Float64=1.5,
                  n_iter::Int=3, inflation::Float64=1.0,
                  rng_seed::Int=42, log_fn=println,
                  p_model::Union{SpringSliderParams,Nothing}=nothing,
                  diffusion_fn=nothing)
    N_OBS = length(t_obs)
    rng = Random.MersenneTwister(rng_seed)

    # Initialise prior ensemble
    ens = init_ensemble([0.0, 0.0, 0.0], σ_prior, N; rng=rng)

    # Storage
    ens_f_hist = Vector{Matrix{Float64}}(undef, N_OBS)   # filter posteriors
    ens_p_hist = Vector{Matrix{Float64}}(undef, N_OBS)   # forecast priors

    post_mean_hist   = Vector{Vector{Float64}}(undef, N_OBS)
    post_var_hist    = Vector{Vector{Float64}}(undef, N_OBS)
    prior_mean_hist  = Vector{Vector{Float64}}(undef, N_OBS)
    prior_var_hist   = Vector{Vector{Float64}}(undef, N_OBS)
    skill            = Vector{Float64}(undef, N_OBS)
    z_scores         = Vector{Float64}(undef, N_OBS)
    z_scores_prior   = Vector{Float64}(undef, N_OBS)

    # Dense output at observation times (prior and posterior)
    t_dense        = similar(t_obs)
    ens_mean_x1_dense = Vector{Float64}(undef, N_OBS)
    ens_std_x1_dense  = Vector{Float64}(undef, N_OBS)

    ens_prev  = copy(ens)
    ens_prior_step = similar(ens)
    ens_post  = similar(ens)

    t_prev = t_start

    for n in 1:N_OBS
        dt_n = t_obs[n] - t_prev
        ens_prior0 = copy(ens_prev)   # save starting ensemble for IEnKF

        # Predict (ODE or SDE depending on kwargs)
        if diffusion_fn !== nothing
            p_m = p_model !== nothing ? p_model : p_sys
            enkf_predict_sde!(ens_prior_step, ens_prev, p_m, dt_n, diffusion_fn; rng=rng)
        else
            enkf_predict!(ens_prior_step, ens_prev, p_sys, dt_n)
        end

        # Prior diagnostics
        μ_pr, σ²_pr = ensemble_mean_var(ens_prior_step)
        prior_mean_hist[n] = μ_pr
        prior_var_hist[n]  = σ²_pr
        z_scores_prior[n]  = ensemble_zscore(x_true_obs[:, n], ens_prior_step)
        ens_p_hist[n]      = copy(ens_prior_step)

        # Analysis
        ienkf_analysis!(ens_post, ens_prior_step, ens_prior0,
                        y_obs[n], σ_obs, p_sys, dt_n;
                        n_iter=n_iter, rng=rng, inflation=inflation)

        # Posterior diagnostics
        μ_po, σ²_po = ensemble_mean_var(ens_post)
        post_mean_hist[n]  = μ_po
        post_var_hist[n]   = σ²_po
        z_scores[n]        = ensemble_zscore(x_true_obs[:, n], ens_post)
        skill[n]           = ensemble_quantile_skill(x_true_obs[:, n], ens_post)
        ens_f_hist[n]      = copy(ens_post)

        # Dense output
        t_dense[n]            = t_obs[n]
        ens_mean_x1_dense[n]  = μ_po[1]
        ens_std_x1_dense[n]   = sqrt(max(σ²_po[1], 0.0))

        ens_prev = copy(ens_post)
        t_prev   = t_obs[n]

        if n % 10 == 0
            log_fn("  step $n/$N_OBS  z=$(round(z_scores[n], digits=2))  skill=$(round(skill[n], digits=2))")
        end
    end

    log_fn("  mean skill = $(round(mean(skill), digits=3))")

    # Ensemble RTS smoother
    ens_s_hist = ensemble_smoother(ens_f_hist, ens_p_hist)

    # Smoother diagnostics
    skill_smooth  = Vector{Float64}(undef, N_OBS)
    z_scores_smooth = Vector{Float64}(undef, N_OBS)
    for n in 1:N_OBS
        skill_smooth[n]   = ensemble_quantile_skill(x_true_obs[:, n], ens_s_hist[n])
        z_scores_smooth[n] = ensemble_zscore(x_true_obs[:, n], ens_s_hist[n])
    end

    return (
        post_mean_hist   = post_mean_hist,
        post_var_hist    = post_var_hist,
        prior_mean_hist  = prior_mean_hist,
        prior_var_hist   = prior_var_hist,
        skill            = skill,
        z_scores         = z_scores,
        z_scores_prior   = z_scores_prior,
        z_scores_smooth  = z_scores_smooth,
        skill_smooth     = skill_smooth,
        ens_f_hist       = ens_f_hist,
        ens_s_hist       = ens_s_hist,
        ens_p_hist       = ens_p_hist,
        ens_mean_x1_dense = ens_mean_x1_dense,
        ens_std_x1_dense  = ens_std_x1_dense,
        t_dense           = t_dense,
    )
end
