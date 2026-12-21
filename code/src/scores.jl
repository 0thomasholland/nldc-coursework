"Continuous ranked probability score of equally weighted samples: lower is better, and it is in the units of `truth`."
function crps(samples, truth)
    x = sort(samples)
    n = length(x)
    spread = sum((2i - n - 1) * x[i] for i in 1:n) / n^2
    return mean(abs(v - truth) for v in x) - spread
end

"Share of samples below the truth. Uniform on [0, 1] over many cases if the spread is right."
rank_of(samples, truth) = (count(<(truth), samples) + 0.5) / (length(samples) + 1)

"""
    score(samples, truth) -> NamedTuple of 3-vectors

Error of the mean, standard deviation, CRPS and rank for each variable.
"""
function score(samples::Vector{V3}, truth::V3)
    column(k) = [x[k] for x in samples]
    c = column.(1:3)
    return (error=V3(mean.(c)) - truth, sd=V3(std.(c)),
        crps=V3(crps.(c, truth)), rank=V3(rank_of.(c, truth)))
end

"Bootstrap interval for `stat` over the entries of `v`, resampled whole."
function bootstrap(stat, v; n=4000, level=0.95, rng=Xoshiro(0))
    s = [stat(v[rand(rng, eachindex(v), length(v))]) for _ in 1:n]
    return quantile(filter(!isnan, s), ((1 - level) / 2, (1 + level) / 2))
end

"Ensemble forecast: `out[l]` holds the states `l dt` after `xs`."
function forecast(m, xs, n, dt, rng)
    xs = copy(xs)
    return [copy(propagate!(xs, m, dt, rng)) for _ in 1:n]
end
