using Random
using Statistics
using LinearAlgebra
using DifferentialEquations
using StaticArrays

# ---------------------------------------------------------------------------
# Iterative Ensemble Kalman Filter (IEnKF) - Lag-1 Smoother Version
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
units. Each member gets its own RNG to allow safe Threads.@threads parallelism.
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
# Basic EnKF Analysis (for fallbacks)
# ---------------------------------------------------------------------------

function enkf_analysis!(ens_post::Matrix{Float64}, ens_prior::Matrix{Float64},
                        y_obs::Float64, σ_obs::Float64;
                        rng=Random.GLOBAL_RNG, inflation::Float64=1.0)
    N = size(ens_prior, 2)
    μ = vec(mean(ens_prior, dims=2))
    A = ens_prior .- μ
    P_f = inflation * (A * A') ./ (N - 1)
    HPH = P_f[1, 1]
    K = P_f[:, 1] ./ (HPH + σ_obs^2)
    ε = σ_obs .* randn(rng, N)
    for i in 1:N
        innov = y_obs + ε[i] - ens_prior[1, i]
        ens_post[:, i] = ens_prior[:, i] .+ K .* innov
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Matrix square root helper
# ---------------------------------------------------------------------------

function matsqrt(A::Matrix{Float64})
    F = eigen(Symmetric(A))
    λ = max.(F.values, 0.0)
    return Matrix(F.vectors * Diagonal(sqrt.(λ)) * F.vectors')
end

# ---------------------------------------------------------------------------
# IEnKF-Q analysis step (Algorithm 1, Sakov et al. 2017)
# ---------------------------------------------------------------------------

"""
    ienkf_q_analysis!(ens_post, ens_smooth, ens_prior, y_obs, σ_obs, p_sys, dt_obs, Q_diag;
                      n_iter, ε_tol, rng, inflation, abstol, reltol)

IEnKF-Q: iterative EnKF with additive model error (Sakov, Haussaire & Bocquet 2017).
Provides filtered posterior at t₂ (ens_post) and smoothed posterior at t₁ (ens_smooth).
"""
function ienkf_q_analysis!(ens_post::Matrix{Float64},
                            ens_smooth::Matrix{Float64},
                            ens_prior::Matrix{Float64},
                            y_obs::Float64, σ_obs::Float64,
                            p_sys::SpringSliderParams, dt_obs::Float64,
                            Q_diag::Vector{Float64};
                            n_iter::Int=5, ε_tol::Float64=1e-3,
                            rng=Random.GLOBAL_RNG, inflation::Float64=1.0,
                            abstol=1e-8, reltol=1e-8,
                            n_substeps_internal::Int=1)

    n, m = size(ens_prior)
    m_q  = m
    R    = σ_obs^2

    sqrtQ = sqrt.(max.(Q_diag, 0.0))
    raw_q = sqrtQ .* randn(rng, n, m_q)
    raw_q .-= mean(raw_q, dims=2)
    A2q   = raw_q ./ sqrt(m_q - 1)

    x1a = vec(mean(ens_prior, dims=2))
    A1a = (ens_prior .- x1a) ./ sqrt(m - 1) .* sqrt(inflation)

    w_curr = zeros(m + m_q)
    D      = Matrix{Float64}(I, m + m_q, m + m_q)
    E1     = similar(ens_prior)
    E2     = similar(ens_prior)
    Etmp   = similar(ens_prior)
    dt_sub = dt_obs / n_substeps_internal
    w_max_norm = 5.0 * sqrt(Float64(m + m_q))

    # LM parameters
    μ = 1.0     # damping
    ϵ_bundle = 1e-4 # bundle perturbation parameter (Sakov 2012)

    # Initial evaluation at w = 0
    x1 = x1a .+ A1a * w_curr[1:m]
    E1 .= x1 .+ (A1a .* ϵ_bundle .* sqrt(m - 1))
    copy!(E2, E1)
    for _ in 1:n_substeps_internal
        enkf_predict!(Etmp, E2, p_sys, dt_sub; abstol=abstol, reltol=reltol)
        copy!(E2, Etmp)
    end
    x2_bar = vec(mean(E2, dims=2))
    hE2c = E2[1, :] .- mean(E2[1, :])
    HA2  = hE2c ./ (ϵ_bundle * sqrt(m - 1))
    HA2q = vec(A2q[1, :])
    HA_curr = vcat(HA2, HA2q)
    x2 = x2_bar .+ A2q * w_curr[m+1:end]
    innov_curr = y_obs - x2[1]
    J_curr = 0.5 * dot(w_curr, w_curr) + 0.5 * (innov_curr^2 / R)
    grad_J_curr = w_curr .- (innov_curr / R) .* HA_curr

    if !isfinite(J_curr)
        fill!(ens_post, NaN); fill!(ens_smooth, NaN)
        return nothing
    end

    for iter in 1:n_iter
        # LM-style Hessian
        term1 = 1.0 / (1.0 + μ)
        α = term1 / (R * (1.0 + μ) + dot(HA_curr, HA_curr))
        D .= -α .* (HA_curr * HA_curr')
        @inbounds for k in 1:(m + m_q); D[k, k] += term1; end

        Δw  = -(D * grad_J_curr)
        step_limit = 2.0 * sqrt(Float64(m + m_q))
        if norm(Δw) > step_limit
            Δw .*= (step_limit / norm(Δw))
        end

        w_prop = w_curr .+ Δw
        if !all(isfinite, w_prop) || norm(w_prop) > w_max_norm
            fill!(ens_post, NaN); fill!(ens_smooth, NaN)
            return nothing
        end

        x1_prop = x1a .+ A1a * w_prop[1:m]
        E1 .= x1_prop .+ (A1a .* ϵ_bundle .* sqrt(m - 1))
        copy!(E2, E1)
        for _ in 1:n_substeps_internal
            enkf_predict!(Etmp, E2, p_sys, dt_sub; abstol=abstol, reltol=reltol)
            copy!(E2, Etmp)
        end
        x2_bar_prop = vec(mean(E2, dims=2))
        hE2c_prop = E2[1, :] .- mean(E2[1, :])
        HA2_prop  = hE2c_prop ./ (ϵ_bundle * sqrt(m - 1))
        HA_prop = vcat(HA2_prop, HA2q)
        x2_prop = x2_bar_prop .+ A2q * w_prop[m+1:end]
        innov_prop = y_obs - x2_prop[1]
        J_prop = 0.5 * dot(w_prop, w_prop) + 0.5 * (innov_prop^2 / R)

        if J_prop < J_curr
            w_curr .= w_prop
            J_curr = J_prop
            HA_curr .= HA_prop
            innov_curr = innov_prop
            grad_J_curr .= w_curr .- (innov_curr / R) .* HA_curr
            μ /= 2.0
            norm(Δw) < ε_tol && break
        else
            μ *= 4.0
        end
    end

    # Post-convergence: MAP state and posterior anomalies
    w = w_curr
    x1 = x1a .+ A1a * w[1:m]

    # Correct prior at t2 (un-shrunk)
    E1_prior = similar(ens_prior)
    AT_orig  = A1a .* sqrt(m - 1)
    @inbounds for i in 1:m; E1_prior[:, i] = x1 .+ AT_orig[:, i]; end

    E2_prior = similar(ens_prior)
    copy!(E2_prior, E1_prior)
    for _ in 1:n_substeps_internal
        enkf_predict!(Etmp, E2_prior, p_sys, dt_sub; abstol=abstol, reltol=reltol)
        copy!(E2_prior, Etmp)
    end

    x2_ode = vec(mean(E2_prior, dims=2))
    A2_ode = (E2_prior .- x2_ode) ./ sqrt(m - 1)
    x2 = x2_ode .+ A2q * w[m+1:end]

    # Filtered Posterior (t2)
    # Using the converged D to inform the spread
    A_prior = hcat(A2_ode, A2q)
    Pa2 = A_prior * D * A_prior'

    if !all(isfinite, Pa2)
        fill!(ens_post, NaN); fill!(ens_smooth, NaN)
        return nothing
    end

    # Deterministic Size Reduction (SR) preserving right singular vectors
    svd_ref = svd(A1a)
    F_Pa2 = eigen(Symmetric(Pa2))
    λ_Pa2 = max.(F_Pa2.values, 0.0)
    A2_new = F_Pa2.vectors * Diagonal(sqrt.(λ_Pa2)) * svd_ref.Vt .* sqrt(m - 1)
    @inbounds for i in 1:m; ens_post[:, i] = x2 .+ A2_new[:, i]; end

    # Smoothed Posterior (t1)
    D1 = D[1:m, 1:m]
    Ps1 = A1a * D1 * A1a'

    if !all(isfinite, Ps1)
        fill!(ens_post, NaN); fill!(ens_smooth, NaN)
        return nothing
    end

    F_Ps1 = eigen(Symmetric(Ps1))
    λ_Ps1 = max.(F_Ps1.values, 0.0)
    A1_new = F_Ps1.vectors * Diagonal(sqrt.(λ_Ps1)) * svd_ref.Vt .* sqrt(m - 1)
    @inbounds for i in 1:m; ens_smooth[:, i] = x1 .+ A1_new[:, i]; end

    return nothing
end

# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

function ensemble_mean_var(ens::Matrix{Float64})
    μ = vec(mean(ens, dims=2))
    σ² = vec(var(ens, dims=2))
    return μ, σ²
end

function ensemble_zscore(x_true::Vector{Float64}, ens::Matrix{Float64})
    μ1 = mean(ens[1, :])
    σ1 = std(ens[1, :])
    return σ1 > 0 ? (x_true[1] - μ1) / σ1 : 0.0
end

function ensemble_quantile_skill(x_true::Vector{Float64}, ens::Matrix{Float64})
    return mean(ens[1, :] .< x_true[1])
end

# ---------------------------------------------------------------------------
# Full IEnKF-Q Runner
# ---------------------------------------------------------------------------

"""
    run_enkf(t_obs, y_obs, x_true_obs, t_start, p_sys; ...)
    -> NamedTuple

Sequential IEnKF-Q assimilation with lag-1 smoothing.
"""
function run_enkf(t_obs::Vector{Float64}, y_obs::Vector{Float64},
                  x_true_obs::Matrix{Float64}, t_start::Float64,
                  p_sys::SpringSliderParams;
                  N::Int=200, DT_OBS::Float64=4.0,
                  σ_obs::Float64=0.05, σ_prior::Float64=1.5,
                  n_iter::Int=3, inflation::Float64=1.0,
                  rng_seed::Int=42, log_fn=println,
                  p_model::Union{SpringSliderParams,Nothing}=nothing,
                  diffusion_fn=nothing,
                  Q_diag::Union{Vector{Float64},Nothing}=nothing,
                  x0::Vector{Float64}=zeros(3),
                  n_substeps::Int=1,
                  n_substeps_internal::Int=1)
    N_OBS = length(t_obs)
    rng = Random.MersenneTwister(rng_seed)

    ens = init_ensemble(x0, σ_prior, N; rng=rng)

    ens_f_hist = Vector{Matrix{Float64}}(undef, N_OBS)
    ens_s_hist = Vector{Matrix{Float64}}(undef, N_OBS)
    ens_p_hist = Vector{Matrix{Float64}}(undef, N_OBS)

    post_mean_hist   = Vector{Vector{Float64}}(undef, N_OBS)
    post_var_hist    = Vector{Vector{Float64}}(undef, N_OBS)
    prior_mean_hist  = Vector{Vector{Float64}}(undef, N_OBS)
    prior_var_hist   = Vector{Vector{Float64}}(undef, N_OBS)
    skill            = Vector{Float64}(undef, N_OBS)
    z_scores         = Vector{Float64}(undef, N_OBS)
    z_scores_prior   = Vector{Float64}(undef, N_OBS)

    N_DENSE = N_OBS * n_substeps
    t_dense           = Vector{Float64}(undef, N_DENSE)
    ens_mean_x1_dense = Vector{Float64}(undef, N_DENSE)
    ens_std_x1_dense  = Vector{Float64}(undef, N_DENSE)

    ens_prev  = copy(ens)
    ens_prior_step = similar(ens)
    ens_sub   = similar(ens)
    ens_post  = similar(ens)
    ens_smooth = similar(ens)

    t_prev = t_start
    q_val = (Q_diag !== nothing) ? Q_diag : [1e-6, 1e-6, 1e-6]

    for n in 1:N_OBS
        dt_n = t_obs[n] - t_prev
        ens_prior0 = copy(ens_prev)

        dt_sub = dt_n / n_substeps
        copy!(ens_sub, ens_prev)
        for s in 1:n_substeps
            if diffusion_fn !== nothing && Q_diag === nothing
                p_m = p_model !== nothing ? p_model : p_sys
                enkf_predict_sde!(ens_prior_step, ens_sub, p_m, dt_sub, diffusion_fn; rng=rng)
            else
                enkf_predict!(ens_prior_step, ens_sub, p_sys, dt_sub)
            end
            copy!(ens_sub, ens_prior_step)
            d_idx = (n - 1) * n_substeps + s
            t_dense[d_idx]           = t_prev + s * dt_sub
            ens_mean_x1_dense[d_idx] = mean(ens_sub[1, :])
            ens_std_x1_dense[d_idx]  = std(ens_sub[1, :])
        end

        prior_mean_hist[n], prior_var_hist[n] = ensemble_mean_var(ens_prior_step)
        z_scores_prior[n]  = ensemble_zscore(x_true_obs[:, n], ens_prior_step)
        ens_p_hist[n]      = copy(ens_prior_step)

        try
            ienkf_q_analysis!(ens_post, ens_smooth, ens_prior0, y_obs[n], σ_obs, p_sys, dt_n, q_val;
                               n_iter=n_iter, rng=rng, inflation=inflation,
                               n_substeps_internal=n_substeps_internal)
        catch e
            log_fn("  [error] step $n: IEnKF-Q failed with error: $e")
            fill!(ens_post, NaN); fill!(ens_smooth, NaN)
        end

        if !all(isfinite, ens_post)
            log_fn("  [warn] step $n: IEnKF-Q diverged, falling back to EnKF")
            enkf_analysis!(ens_post, ens_prior_step, y_obs[n], σ_obs; rng=rng, inflation=inflation)
            ens_smooth .= ens_prior0
        end

        μ_po, σ²_po = ensemble_mean_var(ens_post)
        post_mean_hist[n], post_var_hist[n] = μ_po, σ²_po
        z_scores[n] = ensemble_zscore(x_true_obs[:, n], ens_post)
        skill[n]    = ensemble_quantile_skill(x_true_obs[:, n], ens_post)
        
        ens_f_hist[n] = copy(ens_post)
        ens_s_hist[n] = copy(ens_smooth)

        d_obs_idx = n * n_substeps
        ens_mean_x1_dense[d_obs_idx] = μ_po[1]
        ens_std_x1_dense[d_obs_idx]  = sqrt(max(σ²_po[1], 0.0))

        ens_prev, t_prev = copy(ens_post), t_obs[n]

        if n % 10 == 0
            log_fn("  step $n/$N_OBS  z=$(round(z_scores[n], digits=2))  skill=$(round(skill[n], digits=2))")
        end
    end

    skill_smooth, z_scores_smooth = Vector{Float64}(undef, N_OBS), Vector{Float64}(undef, N_OBS)
    for n in 1:N_OBS
        skill_smooth[n]   = ensemble_quantile_skill(x_true_obs[:, n], ens_s_hist[n])
        z_scores_smooth[n] = ensemble_zscore(x_true_obs[:, n], ens_s_hist[n])
    end

    return (
        post_mean_hist = post_mean_hist, post_var_hist = post_var_hist,
        prior_mean_hist = prior_mean_hist, prior_var_hist = prior_var_hist,
        skill = skill, z_scores = z_scores, z_scores_prior = z_scores_prior,
        z_scores_smooth = z_scores_smooth, skill_smooth = skill_smooth,
        ens_f_hist = ens_f_hist, ens_s_hist = ens_s_hist, ens_p_hist = ens_p_hist,
        ens_mean_x1_dense = ens_mean_x1_dense, ens_std_x1_dense = ens_std_x1_dense,
        t_dense = t_dense,
    )
end
