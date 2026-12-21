# The time scale shrinks as e^{-x₁} during slip, so one fixed step is either wasteful between
# events or too long during them. The step is set from the current state, before the noise is
# drawn, so the increments stay unbiased.
const STEP = 0.05
@inline step_size(x::V3, step) = step / (1 + exp(x[1]))

"""
    propagate(m, x, T, rng; step) -> V3

Advance one state by `T` with the stochastic Heun scheme. The noise is additive, so Itô and
Stratonovich forms agree.
"""
function propagate(m::Slider, x::V3, T, rng::AbstractRNG; step=STEP)
    quiet = iszero(m.σ)
    t = 0.0
    while t < T
        h = min(step_size(x, step), T - t)
        T - t - h < 1e-12 && (h = T - t; t = Inf)
        dW = quiet ? zero(V3) : sqrt(h) * m.σ .* V3(randn(rng), randn(rng), randn(rng))
        f = drift(x, m)
        x += h / 2 * (f + drift(x + h * f + dW, m)) + dW
        t += h
    end
    return x
end

"Noise-free propagation over `T`."
flow(m, x, T) = propagate(with_noise(m, zero(V3)), x, T, Random.default_rng())

"""
    propagate!(xs, m, T, rng)

Advance a set of states independently, in parallel. The result depends on `rng` but not on
the number of threads.
"""
function propagate!(xs::AbstractVector{V3}, m, T, rng::AbstractRNG)
    chunks = collect(Iterators.partition(eachindex(xs), 64))
    seeds = rand(rng, UInt64, length(chunks))
    Threads.@threads for c in eachindex(chunks)
        r = Xoshiro(seeds[c])
        for i in chunks[c]
            xs[i] = propagate(m, xs[i], T, r)
        end
    end
    return xs
end

"Path from `x0` saved every `dt`, `n + 1` states including the start."
function simulate(m, x0::V3, n, dt, rng::AbstractRNG=Random.default_rng(); step=STEP)
    path = Vector{V3}(undef, n + 1)
    path[1] = x0
    for i in 1:n
        path[i+1] = propagate(m, path[i], dt, rng; step)
    end
    return path
end

"Observations of x₁ with Gaussian error."
observe(path, σ_obs, rng) = [x[1] + σ_obs * randn(rng) for x in path]

const X0 = V3(0.05, 0.0, 0.0)

"`n` states on the attractor of `m`, one every `spacing`, after a transient."
attractor(m, n; spacing=1.0, transient=2000.0, rng=Xoshiro(0), x0=X0) =
    simulate(m, propagate(m, x0, transient, rng), n - 1, spacing, rng)

"""
    slip_events(m, x, T, rng; threshold=0.0) -> (times, peaks, end state)

Peak x₁ of every slip event in `T`. An event is a stretch with x₁ above `threshold`; it ends
when x₁ falls 0.5 below it, so noise at the threshold does not split it.
"""
function slip_events(m::Slider, x::V3, T, rng; threshold=0.0, step=STEP)
    times, peaks = Float64[], Float64[]
    t, slipping, peak, t_peak = 0.0, x[1] > threshold, -Inf, 0.0
    skip = slipping            # an event under way at the start has an unknown peak
    while t < T
        h = min(step_size(x, step), T - t)
        x = propagate(m, x, h, rng; step=Inf)
        t += h
        if x[1] > threshold
            slipping = true
            x[1] > peak && (peak = x[1]; t_peak = t)
        elseif slipping && x[1] < threshold - 0.5
            skip || (push!(times, t_peak); push!(peaks, peak))
            slipping, skip, peak = false, false, -Inf
        end
        T - t < 1e-12 && break
    end
    return times, peaks, x
end

"""
    next_event(m, x, T, rng; level=0.0) -> time

Time until x₁ next rises through `level`, or `Inf` if that is after `T`. A state already above
`level` has to drop 0.5 below it first.
"""
function next_event(m::Slider, x::V3, T, rng; level=0.0, step=STEP)
    t, armed = 0.0, x[1] < level
    while t < T
        h = min(step_size(x, step), T - t)
        x = propagate(m, x, h, rng; step=Inf)
        t += h
        armed && x[1] > level && return t
        armed |= x[1] < level - 0.5
    end
    return Inf
end
