"""
Gaussian belief about the state at the start of an assimilation.
"""
struct Prior
    mean::V3
    sd::V3
end
Base.rand(rng::AbstractRNG, b::Prior) = b.mean + b.sd .* V3(randn(rng), randn(rng), randn(rng))

"""
What every filter returns. `samples[k]` are equally weighted posterior states after
observation `k`. `loglik[k]` is the log density the filter gave observation `k` before seeing
it, so its sum scores the model behind the filter. `info` holds a health measure per step:
effective sample size (particles), mass kept on the grid, or iterations (IEnKF).
"""
struct Estimate
    samples::Vector{Vector{V3}}
    loglik::Vector{Float64}
    info::Vector{Float64}
end

"`assimilate(filter, model, prior, y, Δt, σ_obs, rng) -> Estimate`: `y[k]` observes x₁ at `k Δt`."
function assimilate end

noisefree(m::Slider) = iszero(m.σ)
gauss_logpdf(d, v) = -0.5 * (d^2 / v + log(2π * v))

"Log of the mean of `exp.(l)`, and the normalised weights."
function weigh(l)
    top = maximum(l)
    w = exp.(l .- top)
    s = sum(w)
    return top + log(s / length(l)), w ./ s
end

function resample(xs, w, rng, n=length(xs))
    out = similar(xs, n)
    u, c, j = rand(rng) / n, w[1], 1
    for i in 1:n
        while u > c && j < length(w)
            j += 1
            c += w[j]
        end
        out[i] = xs[j]
        u += 1 / n
    end
    return out
end

"""
    ParticleFilter(n; kernel=0.1, wide=8, spinup=20.0)

Bootstrap particle filter (Gordon et al. 1993) with systematic resampling at every
observation. A model without noise never separates copies of a particle, so for such models
the resampled particles are spread by a kernel of relative width `kernel` that keeps their
mean and covariance (Liu & West 2001).

The first observations cut a broad prior down to a thin set, and that is where a filter loses
the truth. So it runs `wide * n` particles until time `spinup`, then `n`.
"""
struct ParticleFilter
    n::Int
    kernel::Float64
    wide::Int
    spinup::Float64
end
ParticleFilter(n; kernel=0.1, wide=8, spinup=20.0) = ParticleFilter(n, kernel, wide, spinup)

function assimilate(f::ParticleFilter, m, prior::Prior, y, Δt, σ_obs, rng)
    xs = [rand(rng, prior) for _ in 1:f.wide*f.n]
    out = Estimate(Vector{V3}[], Float64[], Float64[])
    for (k, yk) in enumerate(y)
        propagate!(xs, m, Δt, rng)
        l, w = weigh([gauss_logpdf(yk - x[1], σ_obs^2) for x in xs])
        xs = resample(xs, w, rng, k * Δt < f.spinup ? length(xs) : f.n)
        noisefree(m) && smooth_kernel!(xs, f.kernel, rng)
        push!(out.samples, copy(xs)); push!(out.loglik, l); push!(out.info, 1 / sum(abs2, w))
    end
    return out
end

function smooth_kernel!(xs, h, rng)
    μ, a = mean(xs), sqrt(1 - h^2)
    L = h * half(cov3(xs))
    for i in eachindex(xs)
        xs[i] = μ + a * (xs[i] - μ) + L * V3(randn(rng), randn(rng), randn(rng))
    end
    return xs
end

function cov3(xs)
    μ = mean(xs)
    return sum((x - μ) * (x - μ)' for x in xs) / (length(xs) - 1)
end

"Symmetric square root of a covariance."
function half(P)
    F = eigen(Symmetric(Matrix(P)))
    return SMatrix{3,3}(F.vectors * Diagonal(sqrt.(max.(F.values, 0.0))) * F.vectors')
end
