# ─────────────────────────────────────────────────────────────────────────────
# da.jl  —  Data assimilation methods for the spring-slider SDE system
#
# Methods (all per da_specification.md):
#   Bootstrap PF          §5   — correctness reference
#   IEnKF-Q transform     §4.2 — full joint (u,v) Gauss-Newton
#   IEnKF-Q decoupled     §4.3 — factored form for linear H
#   RBPF Case 1           §6.1 — noise on x₁ only
#   RBPF Case 2           §6.2 — noise on x₂,x₃; per-particle Kalman
#   Twin experiment       §7
#   Diagnostics           §8
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# §1  Noise ensemble factory
# ─────────────────────────────────────────────────────────────────────────────

"""
    make_Aq(noise_case::Symbol, σ) -> Matrix{Float64}   # 3 × mq

Return the noise anomaly matrix A^q satisfying A^q (A^q)' = Q.

  Case 1 (:x1):  mq=1, A^q = σ e₁
  Case 2 (:x23): mq=2, A^q = [σ₂ e₂, σ₃ e₃]  (σ is a 2-vector [σ₂,σ₃])
"""
function make_Aq(noise_case::Symbol, σ)
    if noise_case === :x1
        return reshape([σ, 0.0, 0.0], 3, 1)
    elseif noise_case === :x23
        σ2, σ3 = σ[1], σ[2]
        return [0.0 0.0; σ2 0.0; 0.0 σ3]
    else
        error("noise_case must be :x1 or :x23")
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# §2  Ensemble utilities
# ─────────────────────────────────────────────────────────────────────────────

"""Ensemble mean: x̄ = E*1/m  (n-vector)."""
@inline ens_mean(E::Matrix) = vec(mean(E, dims=2))

"""
    ens_anomalies(E) -> (x̄, A)

Centred anomaly matrix A = (E - x̄ 1') / √(m-1)  so that P = A A'.
"""
function ens_anomalies(E::Matrix)
    x̄ = ens_mean(E)
    A = (E .- x̄) ./ sqrt(size(E, 2) - 1)
    return x̄, A
end

"""
    matsqrt(A) -> B  s.t. B B = A  (symmetric positive-semidefinite square root)
"""
function matsqrt(A::AbstractMatrix)
    F = eigen(Symmetric(A))
    λ = max.(F.values, 0.0)
    return F.vectors * Diagonal(sqrt.(λ)) * F.vectors'
end

"""
    matsqrt_inv(A) -> B s.t. B = A^{-1/2}  (clips tiny eigenvalues)
"""
function matsqrt_inv(A::AbstractMatrix)
    F = eigen(Symmetric(A))
    λ = max.(F.values, 1e-14)
    return F.vectors * Diagonal(1.0 ./ sqrt.(λ)) * F.vectors'
end

"""
    systematic_resample(w, N; rng) -> Vector{Int}

Systematic resampling. Given normalised weights `w`, return N particle indices.
"""
function systematic_resample(w::AbstractVector, N::Int; rng=Random.GLOBAL_RNG)
    C = cumsum(w)
    C[end] = 1.0          # guard against floating-point shortfall
    idx = Vector{Int}(undef, N)
    u1 = rand(rng) / N
    j = 1
    for i in 1:N
        u = u1 + (i - 1) / N
        while C[j] < u && j < length(C)
            j += 1
        end
        idx[i] = j
    end
    return idx
end

"""
    rand_mean_preserving_rotation(m, rng) -> O ∈ ℝ^{m×m}

Orthogonal matrix that maps the zero-mean subspace to itself.
Embed a random (m-1)×(m-1) rotation in the complement of 1/√m.
"""
function rand_mean_preserving_rotation(m::Int, rng)
    # Build orthonormal basis Q whose first column is the all-ones direction.
    # Use Gram-Schmidt: fix q₁ = 1/√m, fill remaining columns randomly.
    Q = zeros(m, m)
    Q[:, 1] = ones(m) ./ sqrt(m)
    for k in 2:m
        v = randn(rng, m)
        for l in 1:k-1
            v .-= dot(v, Q[:, l]) .* Q[:, l]
        end
        nv = norm(v)
        nv < 1e-12 && (v = randn(rng, m); for l in 1:k-1; v .-= dot(v,Q[:,l]).*Q[:,l]; end; nv = norm(v))
        Q[:, k] = v ./ norm(v)
    end
    # Random (m-1)×(m-1) rotation in the complement of 1/√m
    R_small = Matrix(qr(randn(rng, m-1, m-1)).Q)
    # Build full rotation: identity on e₁ direction, R_small on the rest
    O_block = Matrix{Float64}(I, m, m)
    O_block[2:end, 2:end] = R_small
    # O in original basis: Q * O_block * Q'
    return Q * O_block * Q'
end

"""
    svd_size_reduce(A, m, rng) -> Â ∈ ℝ^{n×m}

Reduce an n×(m+mq) anomaly matrix to n×m:
  • Retain m-1 leading left singular vectors × singular values.
  • m-th column = −sum of others (preserves zero row-mean).
  • Apply random mean-preserving rotation.
"""
function svd_size_reduce(A::Matrix, m::Int, rng)
    F = svd(A)
    k = min(m - 1, length(F.S))
    A_red = F.U[:, 1:k] * Diagonal(F.S[1:k])          # n × (m-1), possibly padded below
    # Pad with zeros if k < m-1
    if k < m - 1
        A_red = hcat(A_red, zeros(size(A, 1), m - 1 - k))
    end
    last_col = -vec(sum(A_red, dims=2))
    A_out = hcat(A_red, last_col)                      # n × m, zero row-means
    O = rand_mean_preserving_rotation(m, rng)
    return A_out * O
end

# ─────────────────────────────────────────────────────────────────────────────
# §3  Forward model operators
# ─────────────────────────────────────────────────────────────────────────────

"""
    da_predict!(E_new, E, p_sys, dt; abstol, reltol)

Propagate each column of E (3×m) via ODE over [0, dt].
Uses Vern9 adaptive solver. Parallel over columns.
"""
function da_predict!(E_new::Matrix, E::Matrix, p_sys::SpringSliderParams, dt::Float64;
                     abstol=1e-8, reltol=1e-8)
    m = size(E, 2)
    prob0 = ODEProblem(ode!, E[:, 1], (0.0, dt), p_sys)
    Threads.@threads for j in 1:m
        sol = solve(remake(prob0; u0=E[:, j]), Vern9();
                    abstol=abstol, reltol=reltol,
                    save_everystep=false, verbose=false)
        E_new[:, j] = sol.u[end]
    end
end

"""
    da_predict_sde!(E_new, E, p_sys, dt, diffusion_fn; dt_inner, rng)

Propagate each column of E via SDE over [0, dt] using EulerHeun.
Each thread gets its own RNG derived from `rng`.
"""
function da_predict_sde!(E_new::Matrix, E::Matrix, p_sys::SpringSliderParams,
                         dt::Float64, diffusion_fn;
                         dt_inner::Float64=0.0005, rng=Random.GLOBAL_RNG)
    m = size(E, 2)
    rngs = [Random.MersenneTwister(rand(rng, UInt32)) for _ in 1:m]
    prob_sde = SDEProblem(ode!, diffusion_fn, E[:, 1], (0.0, dt), p_sys;
                          noise_rate_prototype=zeros(3))
    prob_ode = ODEProblem(ode!, E[:, 1], (0.0, dt), p_sys)
    Threads.@threads for j in 1:m
        sol = solve(remake(prob_sde; u0=E[:, j]), EulerHeun();
                    dt=dt_inner, save_everystep=false, verbose=false,
                    rng=rngs[j])
        u_end = sol.u[end]
        if any(!isfinite, u_end)
            # Fall back to ODE (no noise) to keep the filter alive
            sol_ode = solve(remake(prob_ode; u0=E[:, j]), Vern9();
                            abstol=1e-8, reltol=1e-8,
                            save_everystep=false, verbose=false)
            u_end = sol_ode.u[end]
        end
        E_new[:, j] = u_end
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# §4  Bootstrap Particle Filter  (§5 of spec)
# ─────────────────────────────────────────────────────────────────────────────

"""
    BPFState

Mutable state for the bootstrap particle filter.
E : 3×N particles; w : N normalised weights.
"""
mutable struct BPFState
    E::Matrix{Float64}   # 3×N
    w::Vector{Float64}   # N
end

BPFState(E::Matrix) = BPFState(copy(E), fill(1.0 / size(E, 2), size(E, 2)))

"""
    bpf_step!(state, y_obs, σ_obs, p_sys, dt, diffusion_fn; dt_inner, rng)
    -> Neff::Float64

One bootstrap PF cycle (propagate → weight → optional resample).
Returns effective sample size before resampling.
"""
function bpf_step!(state::BPFState, y_obs::Float64, σ_obs::Float64,
                   p_sys::SpringSliderParams, dt::Float64, diffusion_fn;
                   dt_inner::Float64=0.001, rng=Random.GLOBAL_RNG)
    N = size(state.E, 2)
    E_new = similar(state.E)
    # Step 1: propagate
    da_predict_sde!(E_new, state.E, p_sys, dt, diffusion_fn;
                    dt_inner=dt_inner, rng=rng)
    # Step 2: log-weight update (numerically stable)
    R = σ_obs^2
    log_w = log.(state.w)
    for j in 1:N
        log_w[j] += -0.5 * (y_obs - E_new[1, j])^2 / R
    end
    log_w .-= maximum(log_w)
    w_new = exp.(log_w)
    w_new ./= sum(w_new)
    # Step 3: Neff
    Neff = 1.0 / sum(w_new .^ 2)
    # Step 4: resample if Neff < N/2
    if Neff < N / 2
        idx = systematic_resample(w_new, N; rng=rng)
        E_new = E_new[:, idx]
        fill!(w_new, 1.0 / N)
    end
    state.E .= E_new
    state.w .= w_new
    return Neff
end

"""
    run_bpf(t_obs, y_obs, x_true_obs, t_start, p_sys, diffusion_fn;
            N, σ_obs, σ_prior, x0, dt_inner, rng_seed)
    -> NamedTuple

Sequential bootstrap PF.  Returns diagnostics arrays.
"""
function run_bpf(t_obs::Vector{Float64}, y_obs::Vector{Float64},
                 x_true_obs::Matrix{Float64}, t_start::Float64,
                 p_sys::SpringSliderParams, diffusion_fn;
                 N::Int=500, σ_obs::Float64=0.05,
                 σ_prior::Float64=0.5, x0::Vector{Float64}=zeros(3),
                 dt_inner::Float64=0.001, rng_seed::Int=42)
    rng = Random.MersenneTwister(rng_seed)
    K = length(t_obs)
    E0 = x0 .+ σ_prior .* randn(rng, 3, N)
    state = BPFState(E0)

    ens_mean_hist = Vector{Vector{Float64}}(undef, K)
    ens_var_hist  = Vector{Vector{Float64}}(undef, K)
    Neff_hist     = Vector{Float64}(undef, K)
    rmse          = Vector{Float64}(undef, K)
    innov_norm    = Vector{Float64}(undef, K)
    rank_hist_x1  = zeros(Int, N + 1)

    t_prev = t_start
    for k in 1:K
        dt = t_obs[k] - t_prev
        Neff = bpf_step!(state, y_obs[k], σ_obs, p_sys, dt, diffusion_fn;
                         dt_inner=dt_inner, rng=rng)
        μ = state.E * state.w            # weighted mean, n-vector
        A = state.E .- μ
        σ² = vec(sum((A .^ 2) .* state.w', dims=2))

        ens_mean_hist[k] = μ
        ens_var_hist[k]  = σ²
        Neff_hist[k]     = Neff
        rmse[k]          = abs(μ[1] - x_true_obs[1, k])
        # normalised innovation (prior)
        Pf11 = dot(state.w, (state.E[1, :] .- μ[1]) .^ 2)
        innov_norm[k] = (y_obs[k] - μ[1]) / sqrt(Pf11 + σ_obs^2)
        # rank of truth among particles (for rank histogram)
        r = sum(state.E[1, :] .< x_true_obs[1, k]) + 1
        rank_hist_x1[r] += 1

        t_prev = t_obs[k]
    end
    return (ens_mean_hist=ens_mean_hist, ens_var_hist=ens_var_hist,
            Neff_hist=Neff_hist, rmse=rmse, innov_norm=innov_norm,
            rank_hist_x1=rank_hist_x1)
end

# ─────────────────────────────────────────────────────────────────────────────
# §5  IEnKF-Q Transform Variant  (§4.2 of spec)
# ─────────────────────────────────────────────────────────────────────────────

"""
    ienkfq_transform_step!(E_post, E_prior, y_obs, R, p_sys, dt, Aq;
                           n_iter, ε_tol, inflation, rng, abstol, reltol)
    -> n_iters::Int

One IEnKF-Q (transform variant) analysis step.
Writes analysis ensemble at t₂ into E_post.
Returns number of Gauss-Newton iterations used.

Aq : 3×mq noise anomaly matrix (from make_Aq).
"""
function ienkfq_transform_step!(E_post::Matrix, E_prior::Matrix,
                                 y_obs::Float64, R::Float64,
                                 p_sys::SpringSliderParams, dt::Float64,
                                 Aq::Matrix;
                                 n_iter::Int=10, ε_tol::Float64=1e-4,
                                 inflation::Float64=1.0,
                                 rng=Random.GLOBAL_RNG,
                                 abstol=1e-8, reltol=1e-8)
    n, m = size(E_prior)
    mq   = size(Aq, 2)
    M    = m + mq

    # Step 1: initialise
    x̄1a, A1a = ens_anomalies(E_prior)
    A1a .*= sqrt(inflation)       # covariance inflation

    w   = zeros(M)
    D   = Matrix{Float64}(I, M, M)
    E1  = similar(E_prior)
    E2  = similar(E_prior)
    E2tmp = similar(E_prior)

    iter_used = 0
    for iter in 1:n_iter
        iter_used = iter
        # 2a: smoothing transform T = D[1:m,1:m]^{1/2}
        T     = matsqrt(D[1:m, 1:m])
        T_inv = matsqrt_inv(D[1:m, 1:m])
        x1    = x̄1a .+ A1a * w[1:m]
        E1   .= x1 .+ A1a * T .* sqrt(m - 1)   # broadcast: x1 .+ (A1a*T)*√(m-1) col-by-col
        # Column-wise: E1[:,j] = x1 + A1a * T[:,j] * √(m-1)
        # But A1a*T is n×m, so E1 = x1*1' + A1a*T*√(m-1)
        for j in 1:m; E1[:, j] .= x1 .+ A1a * T[:, j] .* sqrt(m - 1); end

        # 2b: propagate
        da_predict!(E2, E1, p_sys, dt; abstol=abstol, reltol=reltol)
        x̄2 = ens_mean(E2)

        # 2c: state estimate at t₂
        x2 = x̄2 .+ Aq * w[m+1:end]

        # 2d: observation anomaly vector ha (length M)
        # HA₂: first row of (E₂ - x̄₂ 1') * T⁻¹ / √(m-1)
        e2c    = E2[1, :] .- x̄2[1]             # centered x₁ components, length m
        ha2    = T_inv * e2c ./ sqrt(m - 1)     # m-vector (T symmetric so T⁻ᵀ = T⁻¹)
        haq    = Aq[1, :]                        # mq-vector
        ha     = vcat(ha2, haq)                  # M-vector

        # 2e: gradient and Woodbury inverse-Hessian
        innov  = y_obs - x2[1]
        denom  = R + dot(ha, ha)
        D     .= I - (ha * ha') ./ denom          # Woodbury (scalar R)
        ∇J     = w .- ha .* (innov / R)
        Δw     = -(D * ∇J)
        w    .+= Δw
        norm(Δw) < ε_tol && break
    end

    # Step 3: final T, propagate analysis ensemble at t₁
    T     = matsqrt(D[1:m, 1:m])
    T_inv = matsqrt_inv(D[1:m, 1:m])
    x1    = x̄1a .+ A1a * w[1:m]
    for j in 1:m; E1[:, j] .= x1 .+ A1a * T[:, j] .* sqrt(m - 1); end
    da_predict!(E2, E1, p_sys, dt; abstol=abstol, reltol=reltol)
    x̄2   = ens_mean(E2)
    x2   = x̄2 .+ Aq * w[m+1:end]

    # Compute A₂ = (E₂ - x̄₂ 1') * T⁻¹  (n×m)
    A2 = (E2 .- x̄2) * T_inv              # n×m
    # Combined anomaly: [A₂/√(m-1), Aq] * D^{1/2}  (n×M)
    Dhalf = matsqrt(D)
    A_comb = hcat(A2 ./ sqrt(m - 1), Aq) * Dhalf

    # Step 4: size reduce M → m
    A2a = svd_size_reduce(A_comb, m, rng) .* sqrt(m - 1)

    # Step 5: output ensemble
    for j in 1:m; E_post[:, j] .= x2 .+ A2a[:, j]; end

    return iter_used
end

"""
    run_ienkfq(t_obs, y_obs, x_true_obs, t_start, p_sys, Aq;
               m, σ_obs, σ_prior, x0, n_iter, ε_tol, inflation, rng_seed,
               abstol, reltol)
    -> NamedTuple

Sequential IEnKF-Q (transform variant) over all observation times.
"""
function run_ienkfq(t_obs::Vector{Float64}, y_obs::Vector{Float64},
                    x_true_obs::Matrix{Float64}, t_start::Float64,
                    p_sys::SpringSliderParams, Aq::Matrix;
                    m::Int=50, σ_obs::Float64=0.05,
                    σ_prior::Float64=0.5, x0::Vector{Float64}=zeros(3),
                    n_iter::Int=10, ε_tol::Float64=1e-4,
                    inflation::Float64=1.0, rng_seed::Int=42,
                    abstol=1e-8, reltol=1e-8)
    rng = Random.MersenneTwister(rng_seed)
    K   = length(t_obs)
    R   = σ_obs^2
    E   = x0 .+ σ_prior .* randn(rng, 3, m)

    ens_mean_hist = Vector{Vector{Float64}}(undef, K)
    ens_var_hist  = Vector{Vector{Float64}}(undef, K)
    innov_norm    = Vector{Float64}(undef, K)
    n_iters_hist  = Vector{Int}(undef, K)
    rmse_x1       = Vector{Float64}(undef, K)
    E_post        = similar(E)

    t_prev = t_start
    for k in 1:K
        dt = t_obs[k] - t_prev

        # Prior spread (before analysis) for innovation normalisation
        x̄f = ens_mean(E)
        Pf11 = var(E[1, :]) * (m - 1) / m

        n_it = ienkfq_transform_step!(E_post, E, y_obs[k], R, p_sys, dt, Aq;
                                       n_iter=n_iter, ε_tol=ε_tol,
                                       inflation=inflation, rng=rng,
                                       abstol=abstol, reltol=reltol)
        if !all(isfinite, E_post)
            @warn "ienkfq_transform_step! diverged at k=$k, keeping prior"
            E_post .= E
        end

        μ = ens_mean(E_post)
        σ² = vec(var(E_post, dims=2))

        ens_mean_hist[k] = μ
        ens_var_hist[k]  = σ²
        innov_norm[k]    = (y_obs[k] - x̄f[1]) / sqrt(Pf11 + R)
        n_iters_hist[k]  = n_it
        rmse_x1[k]       = abs(μ[1] - x_true_obs[1, k])

        E .= E_post
        t_prev = t_obs[k]
    end
    return (ens_mean_hist=ens_mean_hist, ens_var_hist=ens_var_hist,
            innov_norm=innov_norm, n_iters_hist=n_iters_hist, rmse_x1=rmse_x1)
end

# ─────────────────────────────────────────────────────────────────────────────
# §6  IEnKF-Q Decoupled Form  (§4.3 of spec)
# ─────────────────────────────────────────────────────────────────────────────

"""
    ienkfq_decoupled_step!(E_post, E_prior, y_obs, R, p_sys, dt, Aq, Q_diag;
                           n_iter, ε_tol, inflation, rng, abstol, reltol)
    -> n_iters::Int

IEnKF-Q decoupled form (§4.3).  Valid for linear H = e₁ᵀ.

Ru = R + H Q H' (inflated observation variance absorbing model noise on x₁).
Iterates only on u ∈ ℝ^m; solves v analytically.
"""
function ienkfq_decoupled_step!(E_post::Matrix, E_prior::Matrix,
                                 y_obs::Float64, R::Float64,
                                 p_sys::SpringSliderParams, dt::Float64,
                                 Aq::Matrix, Q_diag::Vector{Float64};
                                 n_iter::Int=10, ε_tol::Float64=1e-4,
                                 inflation::Float64=1.0,
                                 rng=Random.GLOBAL_RNG,
                                 abstol=1e-8, reltol=1e-8)
    n, m = size(E_prior)
    mq   = size(Aq, 2)

    # Inflated observation variance  Ru = R + H Q H' = R + Q[1,1]
    Ru = R + Q_diag[1]

    # Initialise
    x̄1a, A1a = ens_anomalies(E_prior)
    A1a .*= sqrt(inflation)

    u   = zeros(m)
    Du  = Matrix{Float64}(I, m, m)
    E1  = similar(E_prior)
    E2  = similar(E_prior)

    iter_used = 0
    for iter in 1:n_iter
        iter_used = iter
        Tu     = matsqrt(Du)
        Tu_inv = matsqrt_inv(Du)
        x1     = x̄1a .+ A1a * u
        for j in 1:m; E1[:, j] .= x1 .+ A1a * Tu[:, j] .* sqrt(m - 1); end
        da_predict!(E2, E1, p_sys, dt; abstol=abstol, reltol=reltol)
        x̄2    = ens_mean(E2)
        e2c    = E2[1, :] .- x̄2[1]
        ha2u   = Tu_inv * e2c ./ sqrt(m - 1)     # m-vector

        innov  = y_obs - x̄2[1]
        denom  = Ru + dot(ha2u, ha2u)
        Du    .= I - (ha2u * ha2u') ./ denom
        ∇Ju    = u .- ha2u .* (innov / Ru)
        Δu     = -(Du * ∇Ju)
        u    .+= Δu
        norm(Δu) < ε_tol && break
    end

    # Step B: solve for v (single non-iterative step)
    Tu     = matsqrt(Du)
    Tu_inv = matsqrt_inv(Du)
    x1_star = x̄1a .+ A1a * u
    # Propagate single member x1_star forward
    E1_star = repeat(x1_star, 1, m)
    da_predict!(E2, E1_star, p_sys, dt; abstol=abstol, reltol=reltol)
    # Use ensemble mean as M(x1*)
    x̄2_star = ens_mean(E2)

    # H Aq = Aq[1,:]
    HAq = Aq[1, :]                              # mq-vector
    HQH = Q_diag[1]                             # scalar H Q H'
    innov_star = y_obs - x̄2_star[1]
    v_star = HAq .* (innov_star / (R + HQH))    # mq-vector

    # Step C: analysis state
    x2_star = x̄2_star .+ Aq * v_star

    # Form analysis ensemble at t₂
    for j in 1:m; E1[:, j] .= x1_star .+ A1a * Tu[:, j] .* sqrt(m - 1); end
    da_predict!(E2, E1, p_sys, dt; abstol=abstol, reltol=reltol)
    x̄2 = ens_mean(E2)
    # Combined anomalies [A₂_nat, Aq] then SVD reduce
    A2_nat = (E2 .- x̄2) ./ sqrt(m - 1)
    # Use Du (m×m) for the ensemble part; no mq contribution to D
    Duhalf = matsqrt(Du)
    A_comb = hcat(A2_nat * Duhalf, Aq)
    A2a    = svd_size_reduce(A_comb, m, rng) .* sqrt(m - 1)
    for j in 1:m; E_post[:, j] .= x2_star .+ A2a[:, j]; end

    return iter_used
end

"""
    run_ienkfq_decoupled(t_obs, y_obs, x_true_obs, t_start, p_sys, Aq, Q_diag; ...)
    -> NamedTuple

Sequential IEnKF-Q (decoupled form) over all observation times.

Returns fields compatible with the legacy `run_enkf` API:
  ens_f_hist, ens_s_hist (= ens_f_hist; no smoother), ens_mean_x1_dense,
  ens_std_x1_dense, t_dense (dense inter-observation tracking at n_substeps
  intervals), z_scores, skill, z_scores_smooth, skill_smooth, innov_norm,
  post_mean_hist, post_var_hist, prior_mean_hist, prior_var_hist, rmse_x1.
"""
function run_ienkfq_decoupled(t_obs::Vector{Float64}, y_obs::Vector{Float64},
                               x_true_obs::Matrix{Float64}, t_start::Float64,
                               p_sys::SpringSliderParams, Aq::Matrix,
                               Q_diag::Vector{Float64};
                               m::Int=50, σ_obs::Float64=0.05,
                               σ_prior::Float64=0.5, x0::Vector{Float64}=zeros(3),
                               n_iter::Int=10, ε_tol::Float64=1e-4,
                               inflation::Float64=1.0, rng_seed::Int=42,
                               n_substeps::Int=1,
                               abstol=1e-8, reltol=1e-8)
    rng = Random.MersenneTwister(rng_seed)
    K       = length(t_obs)
    R       = σ_obs^2
    N_dense = K * n_substeps
    E       = x0 .+ σ_prior .* randn(rng, 3, m)
    E_post  = similar(E)
    E_sub   = similar(E)
    E_tmp   = similar(E)

    ens_mean_hist     = Vector{Vector{Float64}}(undef, K)
    ens_var_hist      = Vector{Vector{Float64}}(undef, K)
    post_mean_hist    = Vector{Vector{Float64}}(undef, K)
    post_var_hist     = Vector{Vector{Float64}}(undef, K)
    prior_mean_hist   = Vector{Vector{Float64}}(undef, K)
    prior_var_hist    = Vector{Vector{Float64}}(undef, K)
    innov_norm        = Vector{Float64}(undef, K)
    n_iters_hist      = Vector{Int}(undef, K)
    rmse_x1           = Vector{Float64}(undef, K)
    z_scores          = Vector{Float64}(undef, K)
    z_scores_prior    = Vector{Float64}(undef, K)
    skill             = Vector{Float64}(undef, K)
    ens_f_hist        = Vector{Matrix{Float64}}(undef, K)
    t_dense           = Vector{Float64}(undef, N_dense)
    ens_mean_x1_dense = Vector{Float64}(undef, N_dense)
    ens_std_x1_dense  = Vector{Float64}(undef, N_dense)

    t_prev = t_start
    for k in 1:K
        dt     = t_obs[k] - t_prev
        dt_sub = dt / n_substeps

        # Dense forecast tracking: propagate analysis ensemble in sub-steps
        copy!(E_sub, E)
        for s in 1:n_substeps
            da_predict!(E_tmp, E_sub, p_sys, dt_sub; abstol=abstol, reltol=reltol)
            copy!(E_sub, E_tmp)
            d_idx = (k - 1) * n_substeps + s
            t_dense[d_idx]           = t_prev + s * dt_sub
            ens_mean_x1_dense[d_idx] = mean(E_sub[1, :])
            ens_std_x1_dense[d_idx]  = std(E_sub[1, :])
        end

        x̄f   = ens_mean(E)
        Pf11 = var(E[1, :]) * (m - 1) / m
        prior_mean_hist[k] = x̄f
        prior_var_hist[k]  = vec(var(E, dims=2))
        z_scores_prior[k]  = Pf11 > 0 ? (x_true_obs[1, k] - x̄f[1]) / sqrt(Pf11) : 0.0

        n_it = ienkfq_decoupled_step!(E_post, E, y_obs[k], R, p_sys, dt, Aq, Q_diag;
                                       n_iter=n_iter, ε_tol=ε_tol,
                                       inflation=inflation, rng=rng,
                                       abstol=abstol, reltol=reltol)
        if !all(isfinite, E_post)
            @warn "ienkfq_decoupled_step! diverged at k=$k, keeping prior"
            E_post .= E
        end

        μ  = ens_mean(E_post)
        σ² = vec(var(E_post, dims=2))
        σ1 = sqrt(max(σ²[1], 0.0))

        ens_mean_hist[k]  = μ
        ens_var_hist[k]   = σ²
        post_mean_hist[k] = μ
        post_var_hist[k]  = σ²
        innov_norm[k]     = (y_obs[k] - x̄f[1]) / sqrt(Pf11 + R)
        n_iters_hist[k]   = n_it
        rmse_x1[k]        = abs(μ[1] - x_true_obs[1, k])
        z_scores[k]       = σ1 > 0 ? (x_true_obs[1, k] - μ[1]) / σ1 : 0.0
        skill[k]          = mean(E_post[1, :] .< x_true_obs[1, k])
        ens_f_hist[k]     = copy(E_post)

        # Override last dense sub-step with analysis posterior
        d_obs_idx = k * n_substeps
        ens_mean_x1_dense[d_obs_idx] = μ[1]
        ens_std_x1_dense[d_obs_idx]  = σ1

        E .= E_post
        t_prev = t_obs[k]
    end
    return (ens_mean_hist=ens_mean_hist, ens_var_hist=ens_var_hist,
            post_mean_hist=post_mean_hist, post_var_hist=post_var_hist,
            prior_mean_hist=prior_mean_hist, prior_var_hist=prior_var_hist,
            innov_norm=innov_norm, n_iters_hist=n_iters_hist, rmse_x1=rmse_x1,
            z_scores=z_scores, z_scores_prior=z_scores_prior,
            z_scores_smooth=z_scores, skill=skill, skill_smooth=skill,
            ens_f_hist=ens_f_hist, ens_s_hist=ens_f_hist,
            ens_mean_x1_dense=ens_mean_x1_dense, ens_std_x1_dense=ens_std_x1_dense,
            t_dense=t_dense)
end

# ─────────────────────────────────────────────────────────────────────────────
# §7  RBPF Case 1  (§6.1 of spec — noise on x₁ only)
# ─────────────────────────────────────────────────────────────────────────────
# Since x₂ and x₃ are deterministic functionals of x₁ (no independent noise),
# this reduces to a standard bootstrap PF on the full state using Case 1 SDE.
# We provide a named wrapper for clarity.

"""
    run_rbpf_case1(t_obs, y_obs, x_true_obs, t_start, p_sys; ...)
    -> NamedTuple

RBPF Case 1 (§6.1): noise only on x₁.  Equivalent to bootstrap PF with
`sde_diffusion!` since x₂, x₃ are deterministic given the x₁ trajectory.
"""
function run_rbpf_case1(t_obs::Vector{Float64}, y_obs::Vector{Float64},
                         x_true_obs::Matrix{Float64}, t_start::Float64,
                         p_sys::SpringSliderParams;
                         N::Int=200, σ_obs::Float64=0.05,
                         σ_prior::Float64=0.5, x0::Vector{Float64}=zeros(3),
                         dt_inner::Float64=0.001, rng_seed::Int=42)
    return run_bpf(t_obs, y_obs, x_true_obs, t_start, p_sys, sde_diffusion!;
                   N=N, σ_obs=σ_obs, σ_prior=σ_prior, x0=x0,
                   dt_inner=dt_inner, rng_seed=rng_seed)
end

# ─────────────────────────────────────────────────────────────────────────────
# §8  RBPF Case 2  (§6.2 of spec — noise on x₂, x₃)
# ─────────────────────────────────────────────────────────────────────────────

"""
    RBPF2Particle

Per-particle state for RBPF Case 2.
x₁ is the sampled component; (μ₂,Σ₂,μ₃,Σ₃) are the conditional Gaussian
sufficient statistics for x₂ and x₃ given the x₁ trajectory.
"""
mutable struct RBPF2Particle
    x1 ::Float64
    μ2 ::Float64
    Σ2 ::Float64
    μ3 ::Float64
    Σ3 ::Float64
end

"""
    rbpf2_propagate!(p, params, σ2, σ3, dt; n_substeps, rng)

Euler-Maruyama propagation of one RBPF Case 2 particle.

  x₁ advances via ODE driven by (x₂_s, x₃_s) sampled from conditionals.
  (μ₂, Σ₂) updated by Kalman prediction (pure drift + diffusion).
  (μ₃, Σ₃) updated by Kalman prediction (linear SDE with time-varying coeffs).
"""
function rbpf2_propagate!(pt::RBPF2Particle, params::SpringSliderParams,
                           σ2::Float64, σ3::Float64, dt::Float64;
                           n_substeps::Int=200, rng=Random.GLOBAL_RNG)
    dτ = dt / n_substeps
    (; β₁, β₂, ρ, κ, v₀, ν) = params
    for _ in 1:n_substeps
        x1 = pt.x1
        x2_s = pt.μ2 + sqrt(max(pt.Σ2, 0.0)) * randn(rng)
        x3_s = pt.μ3 + sqrt(max(pt.Σ3, 0.0)) * randn(rng)
        ex   = exp(x1)
        A    = -κ*(ex - v₀) + ex*(x1*(β₁-1) + x2_s - x3_s) + ρ*ex*(β₂*x1 + x3_s)
        D    = 1.0 + ν*ex
        ẋ1   = A / D
        pt.x1 += ẋ1 * dτ

        # Kalman predict for x₂ (no feedback → pure drift + diffusion)
        ẋ2_mean = -κ*(ex - v₀) - ν*ex*ẋ1
        pt.μ2  += ẋ2_mean * dτ
        pt.Σ2  += σ2^2 * dτ

        # Kalman predict for x₃: exact solution of dx₃ = (a + b x₃)dt + σ₃ dW
        # a = -ρeˣ¹ β₂ x₁,  b = -ρeˣ¹ (< 0, stable)
        # Exact: μ(t+dτ) = e^(b dτ) μ(t) + a(e^(b dτ)-1)/b
        #        Σ(t+dτ) = e^(2b dτ) Σ(t) + σ₃²(e^(2b dτ)-1)/(2b)
        a    = -ρ * ex * β₂ * x1
        b    = -ρ * ex            # always ≤ 0
        ebdt = exp(b * dτ)
        if abs(b) > 1e-12
            pt.μ3 = ebdt * pt.μ3 + a * (ebdt - 1.0) / b
            e2bdt = ebdt * ebdt
            pt.Σ3 = e2bdt * pt.Σ3 + σ3^2 * (e2bdt - 1.0) / (2*b)
        else
            pt.μ3 += (a + b * pt.μ3) * dτ
            pt.Σ3 += σ3^2 * dτ
        end
        pt.Σ3 = max(pt.Σ3, 0.0)
    end
end

"""
    run_rbpf_case2(t_obs, y_obs, x_true_obs, t_start, p_sys, σ2, σ3; ...)
    -> NamedTuple

RBPF Case 2 (§6.2): noise on x₂, x₃.
Carries per-particle Kalman state (μ₂,Σ₂,μ₃,Σ₃) alongside x₁.
Weights are based on p(y_k | x₁^(j)) = N(y_k; x₁^(j), R) since H=e₁ᵀ.
"""
function run_rbpf_case2(t_obs::Vector{Float64}, y_obs::Vector{Float64},
                         x_true_obs::Matrix{Float64}, t_start::Float64,
                         p_sys::SpringSliderParams, σ2::Float64, σ3::Float64;
                         N::Int=200, σ_obs::Float64=0.05,
                         σ_prior::Float64=0.5, x0::Vector{Float64}=zeros(3),
                         dt_inner_substeps::Int=200, rng_seed::Int=42)
    rng = Random.MersenneTwister(rng_seed)
    K   = length(t_obs)
    R   = σ_obs^2

    # Initialise particles from broad Gaussian
    x0_ens = x0 .+ σ_prior .* randn(rng, 3, N)
    particles = [RBPF2Particle(x0_ens[1,j], x0_ens[2,j], σ_prior^2,
                                x0_ens[3,j], σ_prior^2) for j in 1:N]
    weights   = fill(1.0 / N, N)

    ens_mean_hist = Vector{Vector{Float64}}(undef, K)
    ens_var_hist  = Vector{Vector{Float64}}(undef, K)
    Neff_hist     = Vector{Float64}(undef, K)
    rmse_x1       = Vector{Float64}(undef, K)
    innov_norm    = Vector{Float64}(undef, K)

    t_prev = t_start
    for k in 1:K
        dt = t_obs[k] - t_prev
        # Propagate particles (generate seeds serially before threaded loop)
        seeds = rand(rng, UInt32, N)
        Threads.@threads for j in 1:N
            rbpf2_propagate!(particles[j], p_sys, σ2, σ3, dt;
                             n_substeps=dt_inner_substeps,
                             rng=Random.MersenneTwister(seeds[j]))
        end
        # Weight update
        x1_arr = [particles[j].x1 for j in 1:N]
        log_w  = log.(weights)
        for j in 1:N
            log_w[j] += -0.5 * (y_obs[k] - x1_arr[j])^2 / R
        end
        log_w .-= maximum(log_w)
        weights  = exp.(log_w); weights ./= sum(weights)
        Neff     = 1.0 / sum(weights .^ 2)
        # Weighted moments
        μ1   = dot(weights, x1_arr)
        μ2_w = dot(weights, [particles[j].μ2 for j in 1:N])
        μ3_w = dot(weights, [particles[j].μ3 for j in 1:N])
        Pf11 = dot(weights, (x1_arr .- μ1) .^ 2)

        ens_mean_hist[k] = [μ1, μ2_w, μ3_w]
        ens_var_hist[k]  = [Pf11, 0.0, 0.0]  # only x₁ variance is meaningful from weights
        Neff_hist[k]     = Neff
        rmse_x1[k]       = abs(μ1 - x_true_obs[1, k])
        innov_norm[k]    = (y_obs[k] - μ1) / sqrt(Pf11 + R)

        # Resample if Neff < N/2
        if Neff < N / 2
            idx = systematic_resample(weights, N; rng=rng)
            # Deep copy to avoid aliasing of duplicate particles
            particles = [RBPF2Particle(particles[i].x1, particles[i].μ2, particles[i].Σ2,
                                        particles[i].μ3, particles[i].Σ3) for i in idx]
            fill!(weights, 1.0 / N)
            # Collapse conditional Gaussian after resampling:
            # sample point estimates and reset variance to prevent unbounded growth.
            for j in 1:N
                x2_draw = particles[j].μ2 + sqrt(max(particles[j].Σ2, 0.0)) * randn(rng)
                x3_draw = particles[j].μ3 + sqrt(max(particles[j].Σ3, 0.0)) * randn(rng)
                particles[j].μ2 = x2_draw;  particles[j].Σ2 = 0.0
                particles[j].μ3 = x3_draw;  particles[j].Σ3 = 0.0
            end
        end
        t_prev = t_obs[k]
    end
    return (ens_mean_hist=ens_mean_hist, ens_var_hist=ens_var_hist,
            Neff_hist=Neff_hist, rmse_x1=rmse_x1, innov_norm=innov_norm)
end

# ─────────────────────────────────────────────────────────────────────────────
# §9  Twin experiment harness  (§7 of spec)
# ─────────────────────────────────────────────────────────────────────────────

"""
    generate_truth(p_sys, t_start, t_end, diffusion_fn;
                   dt_fine, spinup, rng_seed)
    -> (t, x)  where x is 3 × length(t)

Integrate truth trajectory on fine fixed timestep using EulerHeun
(different from ensemble solver to avoid inverse crime).
Spins up for `spinup` time units before t_start.
"""
function generate_truth(p_sys::SpringSliderParams, t_start::Float64, t_end::Float64,
                        diffusion_fn;
                        dt_fine::Float64=0.001, spinup::Float64=600.0,
                        rng_seed::Int=1, saveat=nothing)
    rng = Random.MersenneTwister(rng_seed)
    u_spinup = [0.05, 0.0, 0.0]
    # Spin up
    prob_spin = SDEProblem(ode!, diffusion_fn, u_spinup,
                           (0.0, spinup), p_sys;
                           noise_rate_prototype=zeros(3))
    sol_spin = solve(prob_spin, EulerHeun(); dt=dt_fine,
                     save_everystep=false, verbose=false, rng=rng)
    u0_truth = sol_spin.u[end]
    # Main integration: save at specified times or every step
    prob = SDEProblem(ode!, diffusion_fn, u0_truth,
                      (t_start, t_end), p_sys;
                      noise_rate_prototype=zeros(3))
    kw = saveat === nothing ? (save_everystep=true,) : (saveat=saveat,)
    sol = solve(prob, EulerHeun(); dt=dt_fine, verbose=false, rng=rng, kw...)
    t = sol.t
    x = hcat(sol.u...)
    return t, x
end

"""
    generate_truth_ode(p_sys, t_start, t_end; dt_save, spinup, rng_seed)
    -> (t, x)

Deterministic truth trajectory using Vern9 (different from ensemble EulerHeun).
"""
function generate_truth_ode(p_sys::SpringSliderParams, t_start::Float64, t_end::Float64;
                            dt_save::Float64=0.1, spinup::Float64=600.0)
    u0 = [0.05, 0.0, 0.0]
    # Spin up
    prob_spin = ODEProblem(ode!, u0, (0.0, t_start), p_sys)
    sol_spin  = solve(prob_spin, Vern9(); abstol=1e-10, reltol=1e-10,
                      save_everystep=false, verbose=false)
    # Main
    prob = ODEProblem(ode!, sol_spin.u[end], (t_start, t_end), p_sys)
    sol  = solve(prob, Vern9(); abstol=1e-10, reltol=1e-10,
                 saveat=dt_save, verbose=false)
    t = sol.t
    x = hcat(sol.u...)
    return t, x
end

"""
    run_twin_experiment(method, p_sys, noise_case, σ_noise;
                        Δt_obs, σ_obs, m_or_N, t_start, t_end,
                        spinup, n_spinup_cycles, n_trials, rng_seed_base)
    -> NamedTuple with RMSE, innov_norm, etc., averaged over trials

method : :bpf | :ienkfq | :ienkfq_decoupled | :rbpf1 | :rbpf2
noise_case : :x1 | :x23
σ_noise : scalar (Case 1) or [σ₂,σ₃] (Case 2)
"""
function run_twin_experiment(method::Symbol,
                              p_sys::SpringSliderParams,
                              noise_case::Symbol,
                              σ_noise;
                              Δt_obs::Float64=5.0,
                              σ_obs::Float64=0.05,
                              m_or_N::Int=100,
                              t_start::Float64=0.0,
                              t_end::Float64=500.0,
                              spinup::Float64=600.0,
                              n_spinup_cycles::Int=0,
                              n_trials::Int=5,
                              rng_seed_base::Int=100)
    diffusion_fn = (noise_case === :x1) ? sde_diffusion! : sde_diffusion_x23!
    Q_diag = (noise_case === :x1) ?
        [σ_noise^2, 0.0, 0.0] :
        [0.0, σ_noise[1]^2, σ_noise[2]^2]
    Aq = make_Aq(noise_case, σ_noise)

    t_obs = collect(t_start .+ Δt_obs .* (1:(round(Int, (t_end - t_start) / Δt_obs))))
    K = length(t_obs)

    rmse_trials   = zeros(n_trials)
    innov_trials  = zeros(n_trials)

    for trial in 1:n_trials
        rng_truth = rng_seed_base + trial
        rng_filt  = rng_seed_base + 1000 + trial
        # Generate truth saving only at observation times
        t_truth, x_truth = generate_truth(p_sys, t_start, t_end, diffusion_fn;
                                           dt_fine=min(0.001, Δt_obs/20),
                                           spinup=spinup, rng_seed=rng_truth,
                                           saveat=t_obs)
        x_at_obs = x_truth                  # already at obs times
        rng_obs  = Random.MersenneTwister(rng_seed_base + 2000 + trial)
        y_obs    = x_at_obs[1, :] .+ σ_obs .* randn(rng_obs, K)
        # IC on attractor but offset from truth (σ_prior controls spread)
        x0_truth = x_at_obs[:, 1]           # start at truth time-0

        # Run filter
        res = if method === :bpf
            run_bpf(t_obs, y_obs, x_at_obs, t_start, p_sys, diffusion_fn;
                    N=m_or_N, σ_obs=σ_obs, σ_prior=0.5, x0=x0_truth, rng_seed=rng_filt)
        elseif method === :ienkfq
            run_ienkfq(t_obs, y_obs, x_at_obs, t_start, p_sys, Aq;
                       m=m_or_N, σ_obs=σ_obs, σ_prior=0.5, x0=x0_truth,
                       inflation=1.05, rng_seed=rng_filt)
        elseif method === :ienkfq_decoupled
            run_ienkfq_decoupled(t_obs, y_obs, x_at_obs, t_start, p_sys, Aq, Q_diag;
                                 m=m_or_N, σ_obs=σ_obs, σ_prior=0.5, x0=x0_truth,
                                 inflation=1.05, rng_seed=rng_filt)
        elseif method === :rbpf1
            run_rbpf_case1(t_obs, y_obs, x_at_obs, t_start, p_sys;
                           N=m_or_N, σ_obs=σ_obs, σ_prior=0.5, x0=x0_truth, rng_seed=rng_filt)
        elseif method === :rbpf2
            run_rbpf_case2(t_obs, y_obs, x_at_obs, t_start, p_sys,
                           σ_noise[1], σ_noise[2];
                           N=m_or_N, σ_obs=σ_obs, σ_prior=0.5, x0=x0_truth, rng_seed=rng_filt)
        else
            error("Unknown method $method")
        end

        # Skip spinup cycles in metric
        skip = max(1, n_spinup_cycles)
        err_arr = hasproperty(res, :rmse_x1) ? res.rmse_x1 : res.rmse
        rmse_trials[trial]  = sqrt(mean(err_arr[skip:end] .^ 2))
        innov_arr = res.innov_norm[skip:end]
        innov_trials[trial] = mean(innov_arr)
    end

    return (rmse_x1_mean = mean(rmse_trials),
            rmse_x1_std  = std(rmse_trials),
            innov_mean   = mean(innov_trials),
            innov_std    = std(innov_trials),
            rmse_trials  = rmse_trials)
end

# ─────────────────────────────────────────────────────────────────────────────
# §10  Diagnostics  (§8 of spec)
# ─────────────────────────────────────────────────────────────────────────────

"""
    compute_rmse(mean_hist, x_true_obs; spinup=0) -> Vector{Float64}  (3,)

Per-component RMSE over K-spinup cycles.
mean_hist : Vector of n-vectors
"""
function compute_rmse(mean_hist::Vector{<:AbstractVector},
                      x_true_obs::Matrix; spinup::Int=0)
    K = length(mean_hist) - spinup
    n = length(mean_hist[1])
    rmse = zeros(n)
    for k in (spinup+1):length(mean_hist)
        rmse .+= (mean_hist[k] .- x_true_obs[:, k]) .^ 2
    end
    return sqrt.(rmse ./ K)
end

"""
    normalised_innovations(innov_norm) -> (μ, σ)

Mean and std of normalised innovations ζ_k = (y_k - H x̄_kᶠ) / √(H Pᶠ H' + R).
Should satisfy ζ ~ N(0,1) for a calibrated filter.
"""
function normalised_innovations(innov_norm::Vector{Float64})
    return mean(innov_norm), std(innov_norm)
end

"""
    compute_crps_gaussian(μ, σ, y) -> Float64

Analytic CRPS for Gaussian forecast N(μ, σ²).
"""
function compute_crps_gaussian(μ::Float64, σ::Float64, y::Float64)
    z = (y - μ) / σ
    return σ * (z * (2*_Φ(z) - 1) + 2*_φ(z) - 1/sqrt(π))
end
# Standard normal CDF (via SpecialFunctions.erfc) and PDF
_Φ(z) = 0.5 * SpecialFunctions.erfc(-z / sqrt(2))
_φ(z) = exp(-0.5*z^2) / sqrt(2π)
