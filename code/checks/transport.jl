# Why the grid filter pushes probability forwards instead of reading densities backwards.
#
# The submitted code moved a density by p(x) = p₀(Φ⁻¹(x)) |det ∂Φ⁻¹/∂x| at each node. That is
# the right equation, but a slip event squeezes the density into a sheet thinner than a cell,
# the nodes miss it, and normalising hides the loss. This script
#   1. checks that the pointwise scheme below reproduces the submitted filter's output, and
#   2. compares both schemes with 200,000 particles over one prediction.
#
# From code/:  julia --project --threads=auto checks/transport.jl      (about 30 s)

using SpringSlider, JLD2, Printf, Random, Statistics, StaticArrays, LinearAlgebra
import SpringSlider: STEP, step_size, node, cell, normalise!, gauss_logpdf, flow_map, deposit!

"Pre-images of the nodes: lower corner of the cell (0 if off the grid), position in it, Jacobian."
struct PullMap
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

function pull_map(g::GridFilter, m, T)
    n = size(g)
    lo, h = V3(first.(g.axes)), V3(step.(g.axes))
    L = prod(n)
    f = PullMap(zeros(Int32, L), Vector{SVector{3,Float32}}(undef, L), zeros(L))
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
function transport!(q, p, f::PullMap, g::GridFilter)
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

function reproduce_submitted()
    D = load(joinpath(@__DIR__, "data", "submitted_filter.jld2"))
    g, m = GridFilter(D["axes"]), Slider(κ′=0.8544, ν=0.0)
    f = pull_map(g, m, 0.4)
    p = density(g, Prior(zero(V3), V3(1.5, 1.5, 1.5)))
    q = similar(p)
    z = map(D["y_obs"], D["x_true"][1, :]) do y, truth
        for _ in 1:10
            transport!(q, p, f, g)
            p, q = q, p
        end
        p .*= exp.(gauss_logpdf.(y .- g.axes[1], 0.05^2))
        normalise!(p, g)
        μ, s = moments(p, g)
        (truth - μ[1]) / s[1]
    end
    @printf("largest difference from the submitted z-scores: %.1e\n", maximum(abs, z - D["z_scores"]))
end

show3(v) = join([@sprintf("%7.3f", x) for x in v])

function compare(n=60, T=2.0)
    m, prior, rng = Slider(κ′=0.83), Prior(V3(0, -0.5, -0.5), V3(0.5, 0.3, 0.3)), Xoshiro(1)
    xs = propagate!([rand(rng, prior) for _ in 1:200_000], m, T, rng)
    @printf("\n%d t.u. ahead of a Gaussian, %d³ grid. Share of particles that slipped far: %.3f\n", T, n, mean(x[2] < -2 for x in xs))
    println("                       mean                  standard deviation     mass kept")
    @printf("particles        %s  %s\n", show3(mean(xs)), show3(std(xs)))
    g = GridFilter(((-4.5, 6.5, n), (-5.5, 2.0, n), (-5.2, 1.5, n)))
    for substeps in (2, 8, 32)
        f = pull_map(g, m, T / substeps)
        p, kept = density(g, prior), 1.0
        q = similar(p)
        for _ in 1:substeps
            kept *= transport!(q, p, f, g)
            p, q = q, p
        end
        μ, s = moments(p, g)
        @printf("pointwise, %3d  %s  %s  %.3f\n", substeps, show3(μ), show3(s), kept)
    end
    p = density(g, prior)
    q = similar(p)
    kept = deposit!(q, p, flow_map(g, T), g, m)
    μ, s = moments(q, g)
    @printf("deposit         %s  %s  %.3f\n", show3(μ), show3(s), kept)
end

reproduce_submitted()
compare()
