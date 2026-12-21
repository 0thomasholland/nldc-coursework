"""
    lyapunov(m; T, transient=2000, x0) -> (λ, se)

Lyapunov exponents by the QR method of Benettin et al. (1980), descending. The standard
errors come from the spread between 20 blocks of the run.
"""
function lyapunov(m::Slider; T=20_000.0, transient=2000.0, x0=X0, tol=1e-9)
    function rhs(u, _, t)
        x = V3(u[1], u[2], u[3])
        dQ = jacobian(x, m) * SMatrix{3,3}(ntuple(i -> u[i+3], 9))
        return SVector{12}(drift(x, m)..., dQ...)
    end
    x = V3(ode_flow(m, x0, transient; tol))
    Q = SMatrix{3,3}(1.0I)
    prob = ODEProblem(rhs, SVector{12}(x..., Q...), (0.0, 1.0))
    n = round(Int, T)
    growth = Vector{V3}(undef, n)
    for i in 1:n
        u = solve(remake(prob; u0=SVector{12}(x..., Q...)), Vern9(); abstol=tol, reltol=tol, save_everystep=false).u[end]
        x = V3(u[1], u[2], u[3])
        F = qr(SMatrix{3,3}(ntuple(i -> u[i+3], 9)))
        Q = SMatrix{3,3}(F.Q)
        growth[i] = log.(abs.(diag(F.R)))
    end
    blocks = [mean(growth[b]) for b in Iterators.partition(1:n, max(1, n ÷ 20))]
    return mean(growth), std(blocks) / sqrt(length(blocks))
end

"Noise-free propagation with an adaptive high-order solver."
function ode_flow(m::Slider, x::V3, T; tol=1e-10)
    s = solve(ODEProblem((u, _, t) -> drift(u, m), x, (0.0, T)), Vern9();
        abstol=tol, reltol=tol, save_everystep=false, maxiters=10^9)
    s.retcode == ReturnCode.Success || error("solver stopped: $(s.retcode)")
    return s.u[end]
end

"Kaplan–Yorke dimension of a spectrum in descending order."
function kaplan_yorke(λ)
    s = cumsum(λ)
    j = findlast(>=(0), s)
    j === nothing && return 0.0
    j == length(λ) && return Float64(j)
    return j + s[j] / abs(λ[j+1])
end

# Correlation dimension (Grassberger & Procaccia 1983)

"""
    correlation_counts(segments, ε_vals; theiler, n_ref=2000) -> (counts, pairs)

Count pairs closer than each ε between `n_ref` reference points and every point of
several independent trajectories, which costs O(n_ref × n) and so allows long runs.
`counts[k, a, b]` holds pairs within `ε_vals[k]` with the reference in segment `a` and
the other point in `b`; `pairs[a, b]` is the number compared. Pairs in the same segment
closer than `theiler` samples are skipped. `ε_vals` must be sorted.
"""
function correlation_counts(segments, ε_vals; theiler, n_ref=2000)
    n_seg, n_ε = length(segments), length(ε_vals)
    ε²_max = ε_vals[end]^2
    refs = [(a, i) for a in 1:n_seg for i in round.(Int, LinRange(1, length(segments[a]), n_ref ÷ n_seg))]
    found = zeros(Int, n_ε, n_seg, length(refs))
    compared = zeros(Int, n_seg, length(refs))
    Threads.@threads for r in eachindex(refs)
        a, i = refs[r]
        x = segments[a][i]
        for b in 1:n_seg
            @inbounds for j in eachindex(segments[b])
                a == b && abs(i - j) < theiler && continue
                compared[b, r] += 1
                d² = sum(abs2, segments[b][j] - x)
                d² < ε²_max && (found[searchsortedlast(ε_vals, sqrt(d²))+1, b, r] += 1)
            end
        end
    end
    counts, pairs = zeros(Int, n_ε, n_seg, n_seg), zeros(Int, n_seg, n_seg)
    for (r, (a, _)) in enumerate(refs)
        counts[:, a, :] .+= @view found[:, :, r]
        pairs[a, :] .+= @view compared[:, r]
    end
    return cumsum(counts; dims=1), pairs
end

"""
    dimension_fit(ε_vals, counts, pairs, range; keep) -> Float64

Correlation dimension from a straight-line fit over the ε indices in `range`, using the
segments in `keep`.
"""
function dimension_fit(ε_vals, counts, pairs, range; keep=axes(pairs, 1))
    C = [sum(@view counts[k, keep, keep]) for k in range] ./ sum(@view pairs[keep, keep])
    x, y = log.(ε_vals[range]), log.(C)
    return cov(x, y) / var(x)
end

"""
    dimension_jackknife(ε_vals, counts, pairs, range) -> (d₂, standard error)

As `dimension_fit`, with a standard error from leaving out one segment at a time.
"""
function dimension_jackknife(ε_vals, counts, pairs, range)
    n = size(pairs, 1)
    d = [dimension_fit(ε_vals, counts, pairs, range; keep=setdiff(1:n, a)) for a in 1:n]
    return dimension_fit(ε_vals, counts, pairs, range), sqrt((n - 1) / n * sum(abs2, d .- mean(d)))
end
