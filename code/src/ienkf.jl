"""
    IEnKF(n; inflation=1.0, max_iter=20, tol=1e-3)

Iterative ensemble Kalman filter with additive model error: the transform variant of
IEnKF-Q, Algorithm 1 of Sakov et al. (2017). The posterior is Gaussian by construction.

Their algorithm takes the covariance of the model error over one interval as given. Here it
is `noise_covariance`, the noise carried through the linearised model along the mean path,
because noise on x₂ or x₃ reaches the observed x₁ only through the dynamics. Its exact square
root takes the place of a sampled noise ensemble, and since the state has three variables the
reduction back to `n` members loses nothing.
"""
struct IEnKF
    n::Int
    inflation::Float64
    max_iter::Int
    tol::Float64
end
IEnKF(n; inflation=1.0, max_iter=20, tol=1e-3) = IEnKF(n, inflation, max_iter, tol)

"Covariance after `T` of the noise added along the noise-free path from `x`."
function noise_covariance(m::Slider, x::V3, T)
    Σ, P, t = SMatrix{3,3}(Diagonal(m.σ .^ 2)), zero(SMatrix{3,3,Float64}), 0.0
    rate(x, P) = (J = jacobian(x, m); J * P + P * J' + Σ)
    while T - t > 1e-12
        h = min(step_size(x, STEP), T - t)
        f = drift(x, m)
        x_new = x + h / 2 * (f + drift(x + h * f, m))
        k = rate(x, P)
        P += h / 2 * (k + rate(x_new, P + h * k))
        x, t = x_new, t + h
    end
    return P
end

"3 × n matrix of states moved without noise."
flow_all(m, E, T) = reduce(hcat, [flow(m, V3(c), T) for c in eachcol(E)])

function assimilate(f::IEnKF, m, prior::Prior, y, Δt, σ_obs, rng)
    E = reduce(hcat, [rand(rng, prior) for _ in 1:f.n])
    out = Estimate(Vector{V3}[], Float64[], Float64[])
    for yk in y
        E, l, iterations = ienkf_cycle(f, m, E, yk, Δt, σ_obs^2, rng)
        push!(out.samples, [V3(c) for c in eachcol(E)]); push!(out.loglik, l); push!(out.info, iterations)
    end
    return out
end

function ienkf_cycle(f::IEnKF, m, E, y, Δt, R, rng)
    n = f.n
    x1a = vec(mean(E; dims=2))
    A1a = (E .- x1a) .* (sqrt(f.inflation) / sqrt(n - 1))
    Aq = Matrix(half(noise_covariance(m, V3(x1a), Δt)))
    w, D = zeros(n + 3), Matrix(1.0I, n + 3, n + 3)
    local A2, x2
    loglik, iterations = NaN, f.max_iter + 1       # max_iter + 1 marks no convergence
    for i in 1:f.max_iter
        F = eigen(Symmetric(D[1:n, 1:n]))
        root = sqrt.(max.(F.values, 1e-12))
        T = F.vectors * Diagonal(root) * F.vectors'
        E2 = flow_all(m, x1a .+ A1a * w[1:n] .+ A1a * T .* sqrt(n - 1), Δt)
        μ = vec(mean(E2; dims=2))
        A2 = (E2 .- μ) * (F.vectors * Diagonal(1 ./ root) * F.vectors') ./ sqrt(n - 1)
        HA = vcat(A2[1, :], Aq[1, :])
        x2 = μ + Aq * w[n+1:end]
        i == 1 && (loglik = gauss_logpdf(y - x2[1], dot(HA, HA) + R))
        gradient = w - HA * ((y - x2[1]) / R)
        D = I - HA * HA' ./ (R + dot(HA, HA))      # inverse of I + HAᵀR⁻¹HA
        Δw = -D * gradient
        w += Δw
        if norm(Δw) < f.tol
            iterations = i
            break
        end
    end
    A = hcat(A2, Aq)
    L = half(A * D * A')
    # n members with mean x2 and covariance LLᵀ exactly
    Z = randn(rng, 3, n)
    Z .-= mean(Z; dims=2)
    Z = inv(cholesky(Symmetric(Z * Z')).L) * Z .* sqrt(n - 1)
    return x2 .+ L * Z, loglik, iterations
end
