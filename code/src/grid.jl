"""
    GridFilter(axes; substep=1.0)

Bayes filter that stores probability on a regular grid. In a prediction each node hands its
probability to the eight nodes around the point the flow takes it to, in the proportions that
keep the mean. This conserves probability, which reading the density backwards along the flow
does not when a slip event squeezes it into a sheet thinner than a cell (`checks/transport.jl`).
Its cost is a spread of up to half a cell per prediction. The model does not depend on time,
so the image of a node is computed once, when the node first holds probability.

Noise is added every `substep` by a three-point kernel along each axis with the variance of the
Wiener increment, which is exact in the second moment even when the noise is narrower than a
cell. Without noise a prediction is a single step.
"""
struct GridFilter
    axes::NTuple{3,LinRange{Float64,Int}}
    substep::Float64
end
GridFilter(axes; substep=1.0) = GridFilter(Tuple(LinRange(a...) for a in axes), substep)

Base.size(g::GridFilter) = length.(g.axes)
cell(g::GridFilter) = prod(step.(g.axes))
node(g::GridFilter, I) = V3(g.axes[1][I[1]], g.axes[2][I[2]], g.axes[3][I[3]])
substeps(g::GridFilter, m, Δt) = noisefree(m) ? 1 : ceil(Int, Δt / g.substep)

"""
Where the flow over `T` takes each node: the lower corner of the cell (0 if off the grid, -1 if
not computed yet) and the position in it. Filled by `deposit!`.
"""
struct FlowMap
    T::Float64
    corner::Vector{Int32}
    position::Vector{SVector{3,Float32}}
end
flow_map(g::GridFilter, T) = FlowMap(T, fill(Int32(-1), prod(size(g))), fill(zero(SVector{3,Float32}), prod(size(g))))

"Lower corner of the cell that holds `x` (0 if off the grid) and the position in it."
function locate(g::GridFilter, x)
    n = SVector(size(g))
    q = (x - V3(first.(g.axes))) ./ V3(step.(g.axes))
    all(q .>= 0) && all(q .<= n .- 1) || return Int32(0), zero(SVector{3,Float32})
    c = min.(floor.(Int, q), n .- 2)
    return Int32(1 + c[1] + n[1] * (c[2] + n[2] * c[3])), SVector{3,Float32}(q - c)
end

"Give the probability `w` to the eight nodes of a cell."
@inline function share!(q, c, (a, b, d), w)
    s2, s3 = size(q, 1), size(q, 1) * size(q, 2)
    @inbounds for (k, wk) in ((0, 1 - d), (s3, d)), (j, wj) in ((0, 1 - b), (s2, b))
        q[c+j+k] += w * wk * wj * (1 - a)
        q[c+j+k+1] += w * wk * wj * a
    end
end

# Nodes holding less than this share of the largest density are dropped.
const NEGLIGIBLE = 1e-12

"Move the density `p` into `q` and normalise it. Returns the probability that stayed on the grid."
function deposit!(q, p, f::FlowMap, g::GridFilter, m)
    floor_p, nodes = NEGLIGIBLE * maximum(p), CartesianIndices(p)
    Threads.@threads :greedy for i in [i for i in eachindex(p) if p[i] > floor_p && f.corner[i] < 0]
        f.corner[i], f.position[i] = locate(g, flow(m, node(g, nodes[i]), f.T))
    end
    before = sum(p)
    fill!(q, 0.0)
    @inbounds for i in eachindex(p)
        p[i] > floor_p || continue
        c = Int(f.corner[i])
        c > 0 && share!(q, c, f.position[i], p[i])
    end
    return normalise!(q, g) / (before * cell(g))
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

function density(g::GridFilter, b::Prior)
    p = [exp(-0.5 * sum(abs2, (node(g, I) - b.mean) ./ b.sd)) for I in CartesianIndices(size(g))]
    normalise!(p, g)
    return p
end

"Density of a set of states, each shared between the eight nodes around it."
function density(g::GridFilter, xs::AbstractVector{V3})
    p = zeros(size(g))
    for x in xs
        c, position = locate(g, x)
        c > 0 && share!(p, c, position, 1.0)
    end
    normalise!(p, g)
    return p
end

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

function assimilate(g::GridFilter, m, prior, y, Δt, σ_obs, rng; n_samples=2000,
    map=flow_map(g, Δt / substeps(g, m, Δt)))
    p = density(g, prior)
    q = similar(p)
    out = Estimate(Vector{V3}[], Float64[], Float64[])
    for yk in y
        kept = 1.0
        for _ in 1:substeps(g, m, Δt)
            kept *= deposit!(q, p, map, g, m)
            p, q = q, p
            diffuse!(p, q, g, m.σ, map.T)
        end
        p .*= exp.(gauss_logpdf.(yk .- g.axes[1], σ_obs^2))
        l = log(normalise!(p, g))
        push!(out.samples, sample_density(p, g, n_samples, rng)); push!(out.loglik, l); push!(out.info, kept)
    end
    return out
end
