

# ---------------------------------------------------------------------------
# Ensemble Kalman Filter (perturbed-observations variant)
# ---------------------------------------------------------------------------

"""
    init_ensemble(μ, σ_prior, N; rng) -> Matrix{Float64} (3 × N)

Draw N ensemble members from the isotropic Gaussian N(μ, σ_prior² I₃).
Mirrors the `gaussian_prior` setup used by the grid-based filter.
"""
function init_ensemble(μ::AbstractVector, σ_prior::Real, N::Int;
    rng::AbstractRNG=Random.default_rng())
    ens = zeros(3, N)
    for i in 1:N
        ens[:, i] = μ .+ σ_prior .* randn(rng, 3)
    end
    return ens
end

"""
    enkf_predict!(ensemble, p_sys, dt_obs; abstol, reltol)

Prediction step: integrate each ensemble member forward by `dt_obs` using the
deterministic ODE `ode!`. Thread-parallel over members.

Note: the grid-based filter uses *backward* ODE integration (from grid points to
pre-images); the EnKF propagates *forward* from current ensemble member positions.
"""
function enkf_predict!(ensemble::Matrix{Float64},
    p_sys::SpringSliderParams,
    dt_obs::Real;
    abstol::Real=1e-8,
    reltol::Real=1e-8)
    N = size(ensemble, 2)
    # Template problem with SVector u0 — zero-allocation solver path
    u0_template = SVector(0.0, 0.0, 0.0)
    prob_template = ODEProblem(ode_static, u0_template, (0.0, dt_obs), p_sys)
    Threads.@threads for i in 1:N
        u0 = SVector{3,Float64}(ensemble[1, i], ensemble[2, i], ensemble[3, i])
        prob = remake(prob_template; u0=u0)
        sol = solve(prob, Vern9(); abstol, reltol,
            save_everystep=false, verbose=false)
        u_end = sol.u[end]
        ensemble[1, i] = u_end[1]
        ensemble[2, i] = u_end[2]
        ensemble[3, i] = u_end[3]
    end
    return nothing
end

"""
    enkf_analysis!(ensemble, y_obs, σ_obs; rng)

Perturbed-observations EnKF analysis for a scalar Gaussian observation of x₁.

    H = [1, 0, 0],   R = σ_obs²

    K  = P^f H^T (H P^f H^T + R)⁻¹          (3-vector Kalman gain)
    xᵢ^a = xᵢ^f + K (yᵢ − H xᵢ^f),  yᵢ = y_obs + εᵢ,  εᵢ ~ N(0, σ_obs²)

Since H picks out only row 1, all H-products simplify to scalar/vector operations
on the first row of the anomaly matrix, avoiding a full matrix multiply.
"""
function enkf_analysis!(ensemble::Matrix{Float64},
    y_obs::Real,
    σ_obs::Real;
    rng::AbstractRNG=Random.default_rng())
    N = size(ensemble, 2)
    x_bar = vec(mean(ensemble, dims=2))          # ensemble mean (3-vector)
    Hx_bar = x_bar[1]                             # H @ x̄ — scalar since H = [1,0,0]

    # Anomaly matrix A (3 × N): deviations from ensemble mean
    A = ensemble .- x_bar
    H_anomaly = A[1, :]                            # H @ A — first row projects onto x₁

    # Kalman gain: K = P^f H^T / (H P^f H^T + R)
    PHt = (A * H_anomaly) ./ (N - 1)              # P^f H^T  (3-vector)
    HPHtR = dot(H_anomaly, H_anomaly) / (N - 1) + σ_obs^2  # scalar denominator

    K = PHt ./ HPHtR                               # 3-vector Kalman gain

    # Perturbed-observation update: xᵢᵃ = xᵢᶠ + K (yᵢ − H xᵢᶠ)
    for i in 1:N
        ε = σ_obs * randn(rng)             # perturb observation to avoid variance collapse
        innovation = (y_obs + ε) - ensemble[1, i]
        ensemble[:, i] .+= K .* innovation
    end
    return nothing
end

"""
    ensemble_mean_var(ensemble) -> (μ, σ²) as 3-vectors

Sample mean and corrected variance across ensemble members.
Interface mirrors `posterior_mean_var` in `bayesian.jl`.
"""
function ensemble_mean_var(ensemble::Matrix{Float64})
    μ = vec(mean(ensemble, dims=2))
    σ² = vec(var(ensemble, dims=2; corrected=true))
    return μ, σ²
end

"""
    enkf_rank_fraction(ensemble, x_true) -> Float64

Fraction of ensemble x₁ members below the true x₁ value.
Analogous to the grid filter's `true_state_quantile` on the 1-D x₁ marginal:
a well-calibrated EnKF produces values uniform on [0, 1].
"""
function enkf_rank_fraction(ensemble::Matrix{Float64}, x_true::AbstractVector)
    return mean(ensemble[1, :] .< x_true[1])
end
