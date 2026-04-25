

# ---------------------------------------------------------------------------
# Grid-based Bayesian data assimilation
# (Al-Attar, Data Assimilation course notes)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Grid helpers — reduce repeated boilerplate across grid functions
# ---------------------------------------------------------------------------

"""Volume element dV = dx₁ × dx₂ × dx₃ for grid quadrature."""
grid_volume(x1_nodes, x2_nodes, x3_nodes) = step(x1_nodes) * step(x2_nodes) * step(x3_nodes)

"""Normalise a PDF in-place so ∑ p × dV = 1. No-op if total mass is zero."""
function normalise_pdf!(p, x1_nodes, x2_nodes, x3_nodes)
    dV = grid_volume(x1_nodes, x2_nodes, x3_nodes)
    total = sum(p) * dV
    total > 0 && (p ./= total)
    return nothing
end

"""Grid axis bounds as (lo1, hi1, lo2, hi2, lo3, hi3)."""
grid_bounds(x1_nodes, x2_nodes, x3_nodes) = (
    x1_nodes[1], x1_nodes[end],
    x2_nodes[1], x2_nodes[end],
    x3_nodes[1], x3_nodes[end]
)

"""Check whether a 3D point lies within the grid bounds."""
function in_grid_bounds(x1, x2, x3, bounds)
    lo1, hi1, lo2, hi2, lo3, hi3 = bounds
    return lo1 <= x1 <= hi1 && lo2 <= x2 <= hi2 && lo3 <= x3 <= hi3
end

"""Convert flat thread index to (i, j, k) for an (n1 × n2 × n3) grid."""
function flat_to_ijk(idx, n1, n2)
    k = (idx - 1) ÷ (n1 * n2) + 1
    rem1 = (idx - 1) % (n1 * n2)
    j = rem1 ÷ n1 + 1
    i = rem1 % n1 + 1
    return i, j, k
end

# ---------------------------------------------------------------------------
# Grid construction and prior distributions
# ---------------------------------------------------------------------------

"""
    make_grid(traj; n_per_axis=50, margin=0.2)
    -> (x1_nodes, x2_nodes, x3_nodes, dx)

Build a 3D grid covering the attractor bounding box plus `margin` fraction padding.

Returns:
- `x1_nodes`, `x2_nodes`, `x3_nodes`: 1D node arrays (length n_per_axis each)
- `dx`: tuple of grid spacings (dx1, dx2, dx3)
"""
function make_grid(traj; n_per_axis=50, margin=0.2)
    lo = minimum(traj, dims=1)[1, :]
    hi = maximum(traj, dims=1)[1, :]
    span = hi .- lo
    lo .-= margin .* span
    hi .+= margin .* span
    x1_nodes = LinRange(lo[1], hi[1], n_per_axis)
    x2_nodes = LinRange(lo[2], hi[2], n_per_axis)
    x3_nodes = LinRange(lo[3], hi[3], n_per_axis)
    dx = (step(x1_nodes), step(x2_nodes), step(x3_nodes))
    return x1_nodes, x2_nodes, x3_nodes, dx
end

"""
    gaussian_prior(x1_nodes, x2_nodes, x3_nodes, μ, σ_prior=0.1)
    -> Array{Float64, 3}

Initialise a trivariate Gaussian prior PDF on the grid.
`μ` is the 3-vector mean; `σ_prior` is the (isotropic) standard deviation.
The array is normalised so that ∑ p × ΔV = 1.
"""
function gaussian_prior(x1_nodes, x2_nodes, x3_nodes, μ, σ_prior=0.1)
    n1, n2, n3 = length(x1_nodes), length(x2_nodes), length(x3_nodes)
    p = Array{Float64}(undef, n1, n2, n3)
    σ² = σ_prior^2
    @inbounds for k in 1:n3, j in 1:n2, i in 1:n1
        d² = (x1_nodes[i] - μ[1])^2 + (x2_nodes[j] - μ[2])^2 + (x3_nodes[k] - μ[3])^2
        p[i, j, k] = exp(-0.5 * d² / σ²)
    end
    normalise_pdf!(p, x1_nodes, x2_nodes, x3_nodes)
    return p
end


# ---------------------------------------------------------------------------
# Augmented ODE for backward integration + log-Jacobian tracking
# ---------------------------------------------------------------------------
# State: [x₁, x₂, x₃, logJ]
# Forward: dx/dt = f(x),  d(logJ)/dt = tr(J(x))
# Backward (negate f and logJ ODE):
#   dx/dt = -f(x),  d(logJ)/dt = -tr(J(x))
# After backward integration logJ = -∫ tr(Jf) dt, so the pushforward density is:
#   p(x_t) = p_prev(x_0) * exp(logJ)   [= p_prev(x_0) / |det(DΦ)|]

function _aug_backward!(du, u, p_sys, t)
    x1, x2, x3 = u[1], u[2], u[3]
    ex = exp(x1)            # slip velocity scale: V = V₀ eˣ¹
    (; β₁, β₂, ρ, κ, v₀) = p_sys
    spring = κ * (ex - v₀)
    # Backward ODE: du[1:3] = -f(x)
    du[1] = spring - ex * (x1 * (β₁ - 1) + x2 - x3) - ρ * ex * (β₂ * x1 + x3)
    du[2] = spring
    du[3] = ρ * ex * (β₂ * x1 + x3)
    # d(logJ)/dt = -tr(J_forward) under backward integration
    J11 = ex * (-κ + (1 + x1) * (β₁ - 1) + x2 - x3 + ρ * β₂ * (1 + x1) + ρ * x3)
    J33 = -ρ * ex
    # J22 = ∂ẋ₂/∂x₂ = 0 in the quasistatic limit (ν=0): ẋ₂ = -κ(eˣ¹-v₀)
    # depends only on x₁, so tr(J) = J₁₁ + J₃₃ exactly.
    du[4] = -(J11 + J33)
    return nothing
end

function _aug_forward!(du, u, p_sys, t)
    x1, x2, x3 = u[1], u[2], u[3]
    ex = exp(x1)            # slip velocity scale: V = V₀ eˣ¹
    (; β₁, β₂, ρ, κ, v₀) = p_sys
    spring = κ * (ex - v₀)
    # Forward ODE: du[1:3] = f(x)
    du[1] = -spring + ex * (x1 * (β₁ - 1) + x2 - x3) + ρ * ex * (β₂ * x1 + x3)
    du[2] = -spring
    du[3] = -ρ * ex * (β₂ * x1 + x3)
    # d(logJ)/dt = tr(J_forward) under forward integration
    J11 = ex * (-κ + (1 + x1) * (β₁ - 1) + x2 - x3 + ρ * β₂ * (1 + x1) + ρ * x3)
    J33 = -ρ * ex
    du[4] = J11 + J33
    return nothing
end

"""
    predict_step!(p_new, p_prev, x1_nodes, x2_nodes, x3_nodes, p_sys, dt_obs;
                  abstol=1e-8, reltol=1e-8)

Prediction step: push the PDF `p_prev` forward by `dt_obs` using backward
ODE integration with Jacobian-determinant tracking.

For each grid point x_t (at the new time):
  1. Integrate backward by dt_obs → obtain pre-image x_0 and logJ
  2. p_new[x_t] = interpolate(p_prev, x_0) * exp(-logJ)

Mutates `p_new` in place. Uses `Threads.@threads` for parallelism.
"""
function predict_step!(p_new, p_prev, x1_nodes, x2_nodes, x3_nodes,
    p_sys, dt_obs; abstol=1e-8, reltol=1e-8)
    n1, n2, n3 = length(x1_nodes), length(x2_nodes), length(x3_nodes)

    # Gridded(Linear()) wraps p_prev without prefiltering — no extra allocation
    itp = interpolate((x1_nodes, x2_nodes, x3_nodes), p_prev, Gridded(Linear()))
    bounds = grid_bounds(x1_nodes, x2_nodes, x3_nodes)

    u0_template = SVector(0.0, 0.0, 0.0, 0.0)
    prob_template = ODEProblem(aug_backward_static, u0_template, (0.0, dt_obs), p_sys)

    n_total = n1 * n2 * n3
    Threads.@threads for idx in 1:n_total
        i, j, k = flat_to_ijk(idx, n1, n2)

        u0 = SVector(x1_nodes[i], x2_nodes[j], x3_nodes[k], 0.0)
        prob = remake(prob_template; u0=u0)
        sol = solve(prob, Vern9(); abstol, reltol, save_everystep=false,
            verbose=false)
        u_end = sol.u[end]
        x0_1, x0_2, x0_3 = u_end[1], u_end[2], u_end[3]
        logJ = u_end[4]

        if !in_grid_bounds(x0_1, x0_2, x0_3, bounds)
            p_new[i, j, k] = 0.0
        else
            # Clamp logJ to [-30, 30] to prevent exp() overflow/underflow
            logJ_safe = clamp(logJ, -30.0, 30.0)
            p_new[i, j, k] = itp(x0_1, x0_2, x0_3) * exp(logJ_safe)
        end
    end

    p_new .= max.(p_new, 0.0)  # clip interpolation artefacts near zero
    normalise_pdf!(p_new, x1_nodes, x2_nodes, x3_nodes)
    return nothing
end

"""
    analysis_step!(p_post, p_pred, x1_nodes, x2_nodes, x3_nodes,
                   y_obs, σ_obs)

Analysis step: Bayes update with a scalar Gaussian observation of x₁.

    p_post(x) ∝ L(x) × p_pred(x)
    L(x) = exp(-0.5 * (y_obs - x₁)² / σ_obs²)

Mutates `p_post` in place and normalises.
"""
function analysis_step!(p_post, p_pred, x1_nodes, x2_nodes, x3_nodes,
    y_obs, σ_obs)
    inv2σ² = 0.5 / σ_obs^2
    # Gaussian likelihood vector (depends only on x₁); fused broadcast avoids temp array
    likelihood = @. exp(-inv2σ² * (y_obs - x1_nodes)^2)
    p_post .= reshape(likelihood, :, 1, 1) .* p_pred
    normalise_pdf!(p_post, x1_nodes, x2_nodes, x3_nodes)
    return nothing
end

"""
    reanalysis(p_final, x1_nodes, x2_nodes, x3_nodes, p_sys, T_back;
               n_steps=10, abstol=1e-8, reltol=1e-8)
    -> Array{Float64, 3}

Push the final posterior `p_final` backward by total time `T_back` to obtain
the posterior at the initial time.

Uses `n_steps` sub-steps of `T_back/n_steps` each to avoid large single-step
backward integrations, which cause pre-images to leave the grid and produce
spiky artefacts in the reanalysis density.
"""
function reanalysis(p_final, x1_nodes, x2_nodes, x3_nodes, p_sys, T_back;
    n_steps=10, abstol=1e-8, reltol=1e-8)
    dt_step = T_back / n_steps
    p_current = copy(p_final)
    p_tmp = similar(p_current)
    for _ in 1:n_steps
        predict_step!(p_tmp, p_current, x1_nodes, x2_nodes, x3_nodes,
            p_sys, dt_step; abstol, reltol)
        copy!(p_current, p_tmp)
    end
    return p_current
end

"""
    smooth_step_rts!(p_s_prev, p_f_prev, p_p_next, p_s_next, x1_nodes, x2_nodes, x3_nodes,
                 p_sys, dt_obs; abstol=1e-8, reltol=1e-8)

Smoothing step using the exact forward-backward (RTS) formula on the grid:
  p_s_prev(x_t) = p_f_prev(x_t) * p_s_next(f(x_t)) / p_p_next(f(x_t))

Where:
  - `p_f_prev` is the filter posterior at time `t`
  - `p_p_next` is the filter prediction at time `t+1`
  - `p_s_next` is the smoother posterior at time `t+1`
  - `f(x_t)` is the forward dynamics mapping by `dt_obs`
"""
function smooth_step_rts!(p_s_prev, p_f_prev, p_p_next, p_s_next, x1_nodes, x2_nodes, x3_nodes,
    p_sys, dt_obs; abstol=1e-8, reltol=1e-8, max_ratio=100.0)
    n1, n2, n3 = length(x1_nodes), length(x2_nodes), length(x3_nodes)

    itp_s = interpolate((x1_nodes, x2_nodes, x3_nodes), p_s_next, Gridded(Linear()))
    itp_p = interpolate((x1_nodes, x2_nodes, x3_nodes), p_p_next, Gridded(Linear()))
    bounds = grid_bounds(x1_nodes, x2_nodes, x3_nodes)

    u0_template = SVector(0.0, 0.0, 0.0, 0.0)
    prob_template = ODEProblem(aug_forward_static, u0_template, (0.0, dt_obs), p_sys)

    n_total = n1 * n2 * n3
    Threads.@threads for idx in 1:n_total
        i, j, k = flat_to_ijk(idx, n1, n2)

        u0 = SVector(x1_nodes[i], x2_nodes[j], x3_nodes[k], 0.0)
        prob = remake(prob_template; u0=u0)
        sol = solve(prob, Vern9(); abstol, reltol, save_everystep=false, verbose=false)
        u_end = sol.u[end]
        xn1, xn2, xn3 = u_end[1], u_end[2], u_end[3]

        if !in_grid_bounds(xn1, xn2, xn3, bounds)
            p_s_prev[i, j, k] = 0.0
        else
            val_s = itp_s(xn1, xn2, xn3)
            val_p = itp_p(xn1, xn2, xn3)
            # Cap ratio to prevent smoother blowup under model-truth mismatch
            ratio = (val_p > 1e-12) ? min(val_s / val_p, max_ratio) : 0.0
            p_s_prev[i, j, k] = p_f_prev[i, j, k] * ratio
        end
    end

    p_s_prev .= max.(p_s_prev, 0.0)
    normalise_pdf!(p_s_prev, x1_nodes, x2_nodes, x3_nodes)
    return nothing
end

"""
    smoother_history(p_f_history, p_p_history, x1_nodes, x2_nodes, x3_nodes, p_sys, dt_step;
             abstol=1e-8, reltol=1e-8, x_true_obs=nothing, n_substeps=nothing)
    -> NamedTuple with marginals_x1, marginals_x2, marginals_x3, skill_smooth
"""
function smoother_history(p_f_history, p_p_history, x1_nodes, x2_nodes, x3_nodes, p_sys, dt_step;
    abstol=1e-8, reltol=1e-8, x_true_obs=nothing, n_substeps=nothing, max_ratio=100.0)

    n_steps = length(p_p_history)
    p_s_current = copy(p_f_history[end])
    p_s_prev = similar(p_s_current)

    marginals_x1 = Vector{Vector{Float64}}(undef, n_steps + 1)
    marginals_x2 = Vector{Vector{Float64}}(undef, n_steps + 1)
    marginals_x3 = Vector{Vector{Float64}}(undef, n_steps + 1)
    marginals_x1[end] = marginal_x1(p_s_current, x1_nodes, x2_nodes, x3_nodes)
    marginals_x2[end] = marginal_x2(p_s_current, x1_nodes, x2_nodes, x3_nodes)
    marginals_x3[end] = marginal_x3(p_s_current, x1_nodes, x2_nodes, x3_nodes)

    skill_smooth = nothing
    if !isnothing(x_true_obs) && !isnothing(n_substeps)
        skill_smooth = zeros(size(x_true_obs, 2))
        skill_smooth[end] = true_state_quantile(p_s_current, x1_nodes, x2_nodes, x3_nodes, x_true_obs[:, end])
    end

    for i in n_steps:-1:1
        smooth_step_rts!(p_s_prev, p_f_history[i], p_p_history[i], p_s_current, x1_nodes, x2_nodes, x3_nodes, p_sys, dt_step; abstol, reltol, max_ratio)
        copy!(p_s_current, p_s_prev)
        marginals_x1[i] = marginal_x1(p_s_current, x1_nodes, x2_nodes, x3_nodes)
        marginals_x2[i] = marginal_x2(p_s_current, x1_nodes, x2_nodes, x3_nodes)
        marginals_x3[i] = marginal_x3(p_s_current, x1_nodes, x2_nodes, x3_nodes)

        if !isnothing(skill_smooth)
            idx = i - 1
            if idx > 0 && idx % n_substeps == 0
                obs_idx = idx ÷ n_substeps
                skill_smooth[obs_idx] = true_state_quantile(p_s_current, x1_nodes, x2_nodes, x3_nodes, x_true_obs[:, obs_idx])
            end
        end
    end

    return (
        marginals_x1=marginals_x1,
        marginals_x2=marginals_x2,
        marginals_x3=marginals_x3,
        skill_smooth=skill_smooth,
    )
end

# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

"""
    marginal_x1(p, x1_nodes, x2_nodes, x3_nodes) -> Vector{Float64}

Marginalise the 3D PDF over x₂ and x₃, returning the 1D marginal on x₁.
"""
function marginal_x1(p, x1_nodes, x2_nodes, x3_nodes)
    dx2 = step(x2_nodes)
    dx3 = step(x3_nodes)
    n1 = length(x1_nodes)
    buf = Vector{Float64}(undef, n1)
    sum!(reshape(buf, n1, 1, 1), p)
    buf .*= dx2 * dx3
    return buf
end

"""
    marginal_x2(p, x1_nodes, x2_nodes, x3_nodes) -> Vector{Float64}

Marginalise the 3D PDF over x₁ and x₃, returning the 1D marginal on x₂.
"""
function marginal_x2(p, x1_nodes, x2_nodes, x3_nodes)
    dx1 = step(x1_nodes)
    dx3 = step(x3_nodes)
    n2 = length(x2_nodes)
    buf = Vector{Float64}(undef, n2)
    sum!(reshape(buf, 1, n2, 1), p)
    buf .*= dx1 * dx3
    return buf
end

"""
    marginal_x3(p, x1_nodes, x2_nodes, x3_nodes) -> Vector{Float64}

Marginalise the 3D PDF over x₁ and x₂, returning the 1D marginal on x₃.
"""
function marginal_x3(p, x1_nodes, x2_nodes, x3_nodes)
    dx1 = step(x1_nodes)
    dx2 = step(x2_nodes)
    n3 = length(x3_nodes)
    buf = Vector{Float64}(undef, n3)
    sum!(reshape(buf, 1, 1, n3), p)
    buf .*= dx1 * dx2
    return buf
end

"""
    event_probability(p, x1_nodes, x2_nodes, x3_nodes; threshold=2.0) -> Float64

Compute the total probability mass where x₁ > `threshold` (i.e. the probability
that the system is currently in a stick-slip / earthquake event).
Returns a value in [0, 1].
"""
function event_probability(p, x1_nodes, x2_nodes, x3_nodes; threshold=2.0)
    dV = grid_volume(x1_nodes, x2_nodes, x3_nodes)
    prob = 0.0
    @inbounds for k in 1:length(x3_nodes), j in 1:length(x2_nodes)
        for i in 1:length(x1_nodes)
            x1_nodes[i] > threshold || continue
            prob += p[i, j, k] * dV
        end
    end
    return prob
end

"""
    posterior_mean_var(p, x1_nodes, x2_nodes, x3_nodes)
    -> (μ, σ²) as 3-vectors

Compute the mean and marginal variance of the PDF on the grid.
"""
function posterior_mean_var(p, x1_nodes, x2_nodes, x3_nodes)
    dV = grid_volume(x1_nodes, x2_nodes, x3_nodes)
    n1, n2, n3 = length(x1_nodes), length(x2_nodes), length(x3_nodes)
    # Single-pass: accumulate E[X] and E[X²] simultaneously
    μ1 = 0.0
    μ2 = 0.0
    μ3 = 0.0
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    @inbounds for k in 1:n3, j in 1:n2, i in 1:n1
        pv = p[i, j, k] * dV
        x1 = x1_nodes[i]
        x2 = x2_nodes[j]
        x3 = x3_nodes[k]
        μ1 += x1 * pv
        μ2 += x2 * pv
        μ3 += x3 * pv
        s1 += x1^2 * pv
        s2 += x2^2 * pv
        s3 += x3^2 * pv
    end
    means = [μ1, μ2, μ3]
    variances = [s1 - μ1^2, s2 - μ2^2, s3 - μ3^2]
    return means, variances
end

"""
    kl_divergence(p, q, x1_nodes, x2_nodes, x3_nodes; ε=1e-300) -> Float64

KL divergence D_KL(p ‖ q) = ∫ p log(p/q) dV, evaluated on the shared grid.
Both `p` and `q` must be normalised PDFs on the same grid. Returns 0 when p = 0.
"""
function kl_divergence(p, q, x1_nodes, x2_nodes, x3_nodes; ε=1e-300)
    dV = grid_volume(x1_nodes, x2_nodes, x3_nodes)
    kl = 0.0
    @inbounds for idx in eachindex(p)
        pv = p[idx]
        pv > ε || continue
        kl += pv * log(pv / max(q[idx], ε)) * dV
    end
    return kl
end

"""
    differential_entropy(p, x1_nodes, x2_nodes, x3_nodes; ε=1e-300) -> Float64

Differential entropy H(p) = -∫ p log(p) dV, evaluated on the 3-D grid.
"""
function differential_entropy(p, x1_nodes, x2_nodes, x3_nodes; ε=1e-300)
    dV = grid_volume(x1_nodes, x2_nodes, x3_nodes)
    h = 0.0
    @inbounds for pv in p
        pv > ε || continue
        h -= pv * log(pv) * dV
    end
    return h
end

"""
    attractor_entropy(traj, x1_nodes, x2_nodes, x3_nodes) -> Float64

Estimate the differential entropy of the natural (SRB) measure on the attractor
by binning the trajectory `traj` (3 × n_t matrix) into the grid as a histogram PDF.
Used as the climate baseline H_∞ for predictability analysis.
"""
function attractor_entropy(traj, x1_nodes, x2_nodes, x3_nodes)
    n1, n2, n3 = length(x1_nodes), length(x2_nodes), length(x3_nodes)
    dx1, dx2, dx3 = step(x1_nodes), step(x2_nodes), step(x3_nodes)
    dV = dx1 * dx2 * dx3
    counts = zeros(n1, n2, n3)
    for col in eachcol(traj)
        i = clamp(round(Int, (col[1] - x1_nodes[1]) / dx1) + 1, 1, n1)
        j = clamp(round(Int, (col[2] - x2_nodes[1]) / dx2) + 1, 1, n2)
        k = clamp(round(Int, (col[3] - x3_nodes[1]) / dx3) + 1, 1, n3)
        counts[i, j, k] += 1
    end
    p_hist = counts ./ (sum(counts) * dV)
    return differential_entropy(p_hist, x1_nodes, x2_nodes, x3_nodes)
end

"""
    true_state_quantile(p, x1_nodes, x2_nodes, x3_nodes, x_true)
    -> Float64  (0 to 1)

Return the fraction of total probability mass in grid cells with PDF value
below that at the nearest grid point to `x_true`. A value > 0.5 means the
true state is in the high-density (top-50%) region of the posterior.
"""
function true_state_quantile(p, x1_nodes, x2_nodes, x3_nodes, x_true)
    dx1, dx2, dx3 = step(x1_nodes), step(x2_nodes), step(x3_nodes)
    dV = dx1 * dx2 * dx3
    # Nearest grid index
    i = clamp(round(Int, (x_true[1] - x1_nodes[1]) / dx1) + 1, 1, length(x1_nodes))
    j = clamp(round(Int, (x_true[2] - x2_nodes[1]) / dx2) + 1, 1, length(x2_nodes))
    k = clamp(round(Int, (x_true[3] - x3_nodes[1]) / dx3) + 1, 1, length(x3_nodes))
    p_true = p[i, j, k]
    frac_below = sum(p[p.<p_true]) * dV
    return frac_below
end

# ---------------------------------------------------------------------------
# Full assimilation runner
# ---------------------------------------------------------------------------

"""
    _compute_smoother_zscores(smoother_marginals, x1_nodes, x_true_obs, n_substeps, N_OBS)

Compute z-scores from the RTS smoother marginals at observation times.
"""
function _compute_smoother_zscores(smoother_marginals, x1_nodes, x_true_obs, n_substeps, N_OBS)
    dx1 = step(x1_nodes)
    z_scores = Float64[]
    for n in 1:N_OBS
        idx = 1 + n * n_substeps
        marg = smoother_marginals[idx]
        mu = sum(x1_nodes .* marg) * dx1
        var = sum((x1_nodes .- mu) .^ 2 .* marg) * dx1
        push!(z_scores, (x_true_obs[1, n] - mu) / sqrt(var))
    end
    return z_scores
end

"""
    run_assimilation(t_obs, y_obs, x_true_obs, t_start,
                     x1_nodes, x2_nodes, x3_nodes, p_sys;
                     DT_OBS=4, σ_obs=0.05, n_substeps=10, σ_prior=1.5,
                     log_fn=println)

Run a complete grid-based Bayesian assimilation cycle:
prior → predict/analyse loop → reanalysis → RTS smoother.

Returns a NamedTuple with all diagnostic outputs.
"""
function run_assimilation(t_obs, y_obs, x_true_obs, t_start,
    x1_nodes, x2_nodes, x3_nodes, p_sys;
    DT_OBS=4, σ_obs=0.05, n_substeps=10, σ_prior=1.5,
    log_fn=println)
    N_OBS = length(t_obs)
    DT_SUB = DT_OBS / n_substeps

    # ── Initialise prior ──────────────────────────────────────────────────
    μ_prior = [0.0, 0.0, 0.0]
    p_prior = gaussian_prior(x1_nodes, x2_nodes, x3_nodes, μ_prior, σ_prior)
    p_prior0 = copy(p_prior)

    # ── Pre-allocate result storage ───────────────────────────────────────
    prior_marg_hist = Vector{Vector{Float64}}(undef, N_OBS)
    post_marg_hist = Vector{Vector{Float64}}(undef, N_OBS)
    prior_mean_hist = Vector{Vector{Float64}}(undef, N_OBS)
    prior_var_hist = Vector{Vector{Float64}}(undef, N_OBS)
    post_mean_hist = Vector{Vector{Float64}}(undef, N_OBS)
    post_var_hist = Vector{Vector{Float64}}(undef, N_OBS)
    skill = Vector{Float64}(undef, N_OBS)
    kl_hist = Vector{Float64}(undef, N_OBS)

    n_dense = 1 + N_OBS * n_substeps
    t_prior_dense = Vector{Float64}(undef, n_dense)
    prior_marg_dense   = Vector{Vector{Float64}}(undef, n_dense)
    prior_marg_x2_dense = Vector{Vector{Float64}}(undef, n_dense)
    prior_marg_x3_dense = Vector{Vector{Float64}}(undef, n_dense)
    t_post_dense = Vector{Float64}(undef, n_dense)
    post_marg_dense   = Vector{Vector{Float64}}(undef, n_dense)
    post_marg_x2_dense = Vector{Vector{Float64}}(undef, n_dense)
    post_marg_x3_dense = Vector{Vector{Float64}}(undef, n_dense)

    # ── Working buffers ───────────────────────────────────────────────────
    p_current = copy(p_prior)
    p_pred = similar(p_current)
    p_post = similar(p_current)
    p_sub = similar(p_current)

    # RTS smoother histories
    n_total_substeps = N_OBS * n_substeps
    p_f_history = Vector{Array{Float64,3}}(undef, n_total_substeps + 1)
    p_p_history = Vector{Array{Float64,3}}(undef, n_total_substeps)
    p_f_history[1] = copy(p_prior)

    # Seed dense timelines with initial prior
    let m1 = marginal_x1(p_prior, x1_nodes, x2_nodes, x3_nodes),
        m2 = marginal_x2(p_prior, x1_nodes, x2_nodes, x3_nodes),
        m3 = marginal_x3(p_prior, x1_nodes, x2_nodes, x3_nodes)
        t_prior_dense[1] = t_start
        prior_marg_dense[1]    = m1
        prior_marg_x2_dense[1] = m2
        prior_marg_x3_dense[1] = m3
        t_post_dense[1] = t_start
        post_marg_dense[1]    = copy(m1)
        post_marg_x2_dense[1] = copy(m2)
        post_marg_x3_dense[1] = copy(m3)
    end

    # ── Predict–analyse loop ──────────────────────────────────────────────
    dense_idx = 1
    prog_assim = Progress(N_OBS, 1, "    Assimilating: ")
    for n in 1:N_OBS
        t_n_start = n == 1 ? t_start : t_obs[n-1]
        copy!(p_sub, p_current)

        for s in 1:n_substeps
            predict_step!(p_pred, p_sub, x1_nodes, x2_nodes, x3_nodes,
                p_sys, DT_SUB; abstol=1e-8, reltol=1e-8)
            dense_idx += 1
            t_sub = t_n_start + s * DT_SUB
            marg   = marginal_x1(p_pred, x1_nodes, x2_nodes, x3_nodes)
            marg_2 = marginal_x2(p_pred, x1_nodes, x2_nodes, x3_nodes)
            marg_3 = marginal_x3(p_pred, x1_nodes, x2_nodes, x3_nodes)
            t_prior_dense[dense_idx] = t_sub
            prior_marg_dense[dense_idx]    = marg
            prior_marg_x2_dense[dense_idx] = marg_2
            prior_marg_x3_dense[dense_idx] = marg_3
            t_post_dense[dense_idx] = t_sub
            post_marg_dense[dense_idx]    = copy(marg)
            post_marg_x2_dense[dense_idx] = copy(marg_2)
            post_marg_x3_dense[dense_idx] = copy(marg_3)
            sub_idx = (n - 1) * n_substeps + s
            p_p_history[sub_idx] = copy(p_pred)
            # p_f_history[sub_idx+1] at s==n_substeps is overwritten by p_post below; skip
            s < n_substeps && (p_f_history[sub_idx+1] = copy(p_pred))
            copy!(p_sub, p_pred)
        end

        # Prior diagnostics
        prior_marg_hist[n] = marginal_x1(p_pred, x1_nodes, x2_nodes, x3_nodes)
        μ_pr, σ²_pr = posterior_mean_var(p_pred, x1_nodes, x2_nodes, x3_nodes)
        prior_mean_hist[n] = μ_pr
        prior_var_hist[n] = σ²_pr

        # Analysis update
        analysis_step!(p_post, p_pred, x1_nodes, x2_nodes, x3_nodes, y_obs[n], σ_obs)

        # Overwrite last dense entry with posterior
        post_marg_dense[dense_idx]    = marginal_x1(p_post, x1_nodes, x2_nodes, x3_nodes)
        post_marg_x2_dense[dense_idx] = marginal_x2(p_post, x1_nodes, x2_nodes, x3_nodes)
        post_marg_x3_dense[dense_idx] = marginal_x3(p_post, x1_nodes, x2_nodes, x3_nodes)
        sub_idx_last = n * n_substeps
        p_f_history[sub_idx_last+1] = copy(p_post)

        # Posterior diagnostics
        post_marg_hist[n] = marginal_x1(p_post, x1_nodes, x2_nodes, x3_nodes)
        μ_po, σ²_po = posterior_mean_var(p_post, x1_nodes, x2_nodes, x3_nodes)
        post_mean_hist[n] = μ_po
        post_var_hist[n] = σ²_po

        skill[n] = true_state_quantile(p_post, x1_nodes, x2_nodes, x3_nodes, x_true_obs[:, n])
        kl_hist[n] = kl_divergence(p_post, p_pred, x1_nodes, x2_nodes, x3_nodes)

        p_current, p_post = p_post, p_current
        next!(prog_assim; showvalues=[
            (:μ_post,  round(μ_po[1],        digits=4)),
            (:true_x1, round(x_true_obs[1,n], digits=4)),
            (:skill,   round(skill[n],         digits=3)),
        ])
    end

    # ── Reanalysis ────────────────────────────────────────────────────────
    T_back = N_OBS * DT_OBS
    log_fn("    Reanalysis (T_back=$T_back)...")
    p_reana = reanalysis(p_current, x1_nodes, x2_nodes, x3_nodes, p_sys, T_back;
        abstol=1e-8, reltol=1e-8)

    marg_prior0 = marginal_x1(p_prior0, x1_nodes, x2_nodes, x3_nodes)
    marg_reana = marginal_x1(p_reana, x1_nodes, x2_nodes, x3_nodes)

    # ── Z-scores (filter) ────────────────────────────────────────────────
    z_scores = [(x_true_obs[1, n] - post_mean_hist[n][1]) / sqrt(post_var_hist[n][1])
                for n in 1:N_OBS]
    z_scores_prior = [(x_true_obs[1, n] - prior_mean_hist[n][1]) / sqrt(prior_var_hist[n][1])
                      for n in 1:N_OBS]

    # ── RTS smoother (capped, max_ratio=100) ─────────────────────────────
    log_fn("    Computing RTS smoother (capped, max_ratio=100)...")
    sm = smoother_history(p_f_history, p_p_history,
        x1_nodes, x2_nodes, x3_nodes, p_sys, DT_SUB; abstol=1e-8, reltol=1e-8,
        x_true_obs=x_true_obs, n_substeps=n_substeps, max_ratio=100.0)
    smoother_marginals  = sm.marginals_x1
    smoother_marg_x2    = sm.marginals_x2
    smoother_marg_x3    = sm.marginals_x3
    skill_smooth        = sm.skill_smooth

    z_scores_smooth = _compute_smoother_zscores(
        smoother_marginals, x1_nodes, x_true_obs, n_substeps, N_OBS)

    # ── RTS smoother (uncapped, max_ratio=Inf) ────────────────────────────
    log_fn("    Computing RTS smoother (uncapped, max_ratio=Inf)...")
    sm_unc = smoother_history(p_f_history, p_p_history,
        x1_nodes, x2_nodes, x3_nodes, p_sys, DT_SUB; abstol=1e-8, reltol=1e-8,
        x_true_obs=x_true_obs, n_substeps=n_substeps, max_ratio=Inf)
    smoother_marginals_unc = sm_unc.marginals_x1
    skill_smooth_unc       = sm_unc.skill_smooth

    z_scores_smooth_unc = _compute_smoother_zscores(
        smoother_marginals_unc, x1_nodes, x_true_obs, n_substeps, N_OBS)

    return (
        prior_marg_hist=prior_marg_hist, post_marg_hist=post_marg_hist,
        prior_mean_hist=prior_mean_hist, prior_var_hist=prior_var_hist,
        post_mean_hist=post_mean_hist, post_var_hist=post_var_hist,
        skill=skill, kl_hist=kl_hist,
        marg_prior0=marg_prior0, marg_reana=marg_reana,
        z_scores=z_scores, z_scores_prior=z_scores_prior,
        z_scores_smooth=z_scores_smooth,
        z_scores_smooth_unc=z_scores_smooth_unc,
        t_prior_dense=t_prior_dense, prior_marg_dense=prior_marg_dense,
        t_post_dense=t_post_dense, post_marg_dense=post_marg_dense,
        post_marg_x2_dense=post_marg_x2_dense, post_marg_x3_dense=post_marg_x3_dense,
        smoother_marginals=smoother_marginals,
        smoother_marg_x2=smoother_marg_x2, smoother_marg_x3=smoother_marg_x3,
        skill_smooth=skill_smooth,
        smoother_marginals_unc=smoother_marginals_unc,
        skill_smooth_unc=skill_smooth_unc,
    )
end
