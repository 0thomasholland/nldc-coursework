"""
    GridFilter(axes; substep=1.0)

Bayes filter that stores the density on a regular grid. A density moves with the flow Φ as
p(x) = p₀(Φ⁻¹(x)) |det ∂Φ⁻¹/∂x|. The model does not depend on time, so the pre-image of each node
and its Jacobian are computed once per `substep` and reused. Reading p₀ between nodes by
linear interpolation spreads the density a little at every substep.

Noise is added after each substep by a three-point kernel along each axis with the variance
of the Wiener increment, which is exact in the second moment even when the noise is narrower
than a cell.
"""
struct GridFilter
    axes::NTuple{3,LinRange{Float64,Int}}
    substep::Float64
end
GridFilter(axes; substep=1.0) = GridFilter(Tuple(LinRange(a...) for a in axes), substep)

Base.size(g::GridFilter) = length.(g.axes)
cell(g::GridFilter) = prod(step.(g.axes))
node(g::GridFilter, I) = V3(g.axes[1][I[1]], g.axes[2][I[2]], g.axes[3][I[3]])

"Pre-images of the nodes: lower corner of the cell (0 if off the grid), position in it, Jacobian."
struct FlowMap
    corner::Vector{Int32}
    position::Vector{SVector{3,Float32}}
    jacobian::Vector{Float64}
end

"Classical Runge–Kutta backwards in time, with ∫ tr J along the way. Returns NaN once |x| > 20."
function backward(m::Slider, x::V3, T; step=STEP)
    s, t = 0.0, 0.0
    trace(x) = tr(jacobian(x, m))
    while T - t > 1e-12
        h = min(step_size(x, step), T - t)
        a = drift(x, m)
        x2 = x - h / 2 * a
        b = drift(x2, m)
        x3 = x - h / 2 * b
        c = drift(x3, m)
        x4 = x - h * c
        s += h / 6 * (trace(x) + 2trace(x2) + 2trace(x3) + trace(x4))
        x -= h / 6 * (a + 2b + 2c + drift(x4, m))
        t += h
        maximum(abs, x) < 20 || return x * NaN, 0.0
    end
    return x, exp(-s)
end

function flow_map(g::GridFilter, m, T)
    n = size(g)
    lo, h = V3(first.(g.axes)), V3(step.(g.axes))
    L = prod(n)
    f = FlowMap(zeros(Int32, L), Vector{SVector{3,Float32}}(undef, L), zeros(L))
    nodes = CartesianIndices(n)
    Threads.@threads :dynamic for i in 1:L
        x, J = backward(m, node(g, nodes[i]), T)
        q = (x - lo) ./ h
        all(d -> 0 <= q[d] <= n[d] - 1, 1:3) || continue
        c = min.(floor.(Int, q), SVector(n) .- 2)
        f.corner[i] = 1 + c[1] + n[1] * (c[2] + n[2] * c[3])
        f.position[i] = q - c
        f.jacobian[i] = J
    end
    return f
end

"Move `p` into `q`. Returns the mass before normalising, 1 for a perfect step."
function transport!(q, p, f::FlowMap, g::GridFilter)
    n1, n2, _ = size(g)
    s2, s3 = n1, n1 * n2
    Threads.@threads for i in eachindex(q)
        c = Int(f.corner[i])
        if c == 0
            q[i] = 0.0
            continue
        end
        a, b, d = f.position[i]
        @inbounds begin
            p00 = p[c] * (1 - a) + p[c+1] * a
            p10 = p[c+s2] * (1 - a) + p[c+s2+1] * a
            p01 = p[c+s3] * (1 - a) + p[c+s3+1] * a
            p11 = p[c+s3+s2] * (1 - a) + p[c+s3+s2+1] * a
        end
        q[i] = f.jacobian[i] * ((p00 * (1 - b) + p10 * b) * (1 - d) + (p01 * (1 - b) + p11 * b) * d)
    end
    return normalise!(q, g)
end

function normalise!(p, g::GridFilter)
    mass = sum(p) * cell(g)
    mass > 0 && (p ./= mass)
    return mass
end

"Spread `p` along each axis by a Gaussian of variance `σ² T`."
function diffuse!(p, scratch, g::GridFilter, σ, T)
    for d in 1:3
        r = σ[d]^2 * T / (2 * step(g.axes[d])^2)
        r == 0 && continue
        repeats = ceil(Int, r / 0.25)
        r /= repeats
        e = CartesianIndex(ntuple(==(d), 3))
        n = size(p, d)
        for _ in 1:repeats
            Threads.@threads for I in CartesianIndices(p)
                below = I[d] > 1 ? p[I-e] : p[I]
                above = I[d] < n ? p[I+e] : p[I]
                scratch[I] = (1 - 2r) * p[I] + r * (below + above)
            end
            copyto!(p, scratch)
        end
    end
    return p
end

density(g::GridFilter, b::Prior) =
    (p = [exp(-0.5 * sum(abs2, (node(g, I) - b.mean) ./ b.sd)) for I in CartesianIndices(size(g))]; normalise!(p, g); p)

"Mean and standard deviation of each variable."
function moments(p, g::GridFilter)
    s1, s2 = zero(V3), zero(V3)
    for I in CartesianIndices(p)
        x = node(g, I)
        s1 += p[I] * x
        s2 += p[I] * x .^ 2
    end
    μ = s1 * cell(g)
    return μ, sqrt.(max.(s2 * cell(g) - μ .^ 2, 0.0))
end

"Draw `n` states from the interpolated density."
function sample_density(p, g::GridFilter, n, rng)
    c = cumsum(vec(p))
    nodes, h = CartesianIndices(p), V3(step.(g.axes))
    tent() = V3(rand(rng) - rand(rng), rand(rng) - rand(rng), rand(rng) - rand(rng))
    return [node(g, nodes[min(searchsortedfirst(c, rand(rng) * c[end]), length(c))]) + h .* tent() for _ in 1:n]
end

function assimilate(g::GridFilter, m, prior::Prior, y, Δt, σ_obs, rng;
    n_samples=2000, map=flow_map(g, m, Δt / ceil(Int, Δt / g.substep)), on_posterior=nothing)
    n_sub = ceil(Int, Δt / g.substep)
    p = density(g, prior)
    q = similar(p)
    out = Estimate(Vector{V3}[], Float64[], Float64[])
    for yk in y
        kept = 1.0
        for _ in 1:n_sub
            kept = min(kept, transport!(q, p, map, g))
            p, q = q, p
            diffuse!(p, q, g, m.σ, Δt / n_sub)
        end
        for (i, x1) in enumerate(g.axes[1])
            p[i, :, :] .*= exp(gauss_logpdf(yk - x1, σ_obs^2))
        end
        l = log(normalise!(p, g))
        isnothing(on_posterior) || on_posterior(p)
        push!(out.samples, sample_density(p, g, n_samples, rng)); push!(out.loglik, l); push!(out.info, kept)
    end
    return out
end
