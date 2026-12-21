# Can observations of x₁ show which variable the noise acts on? Simulate data with each type of
# noise, run the particle filter for every candidate model, and compare how well each one
# predicted the data: the sum of its log likelihoods, the evidence of Carrassi et al. (2017).
#
# Each filter runs with two seeds, and the scatter between them is printed next to each gap.
# checks/convergence.jl (model_gap) looked at 12 data sets of 200 t.u. with noise on x₂. A model with
# noise on x₁ lost in all 12 at the full level and clearly in about 8 at a quarter of it. The gaps
# between x₂ and x₃ were mostly near the scatter and could change sign with the number of particles.

include("common.jl")

const N = pick(2, 6, 50)
const N_OBS = pick(10, 50, 200)
const PARTICLES = pick(200, 2000, 2000)
const TRUTHS = GUALANDI .* pick((1 / 4, 1), (1,), (1 / 4, 1))
const LEVELS = GUALANDI .* pick((1 / 4, 1 / 2, 1, 2), (1 / 2, 1), (1 / 4, 1 / 2, 1, 2))
const CANDIDATES = [(type, level) for type in keys(TYPES) for level in LEVELS]
const REGIMES_USED = pick(REGIMES, REGIMES[1:1], REGIMES)

"Log evidence of each type for one data set, from `l[candidate]`: its levels are equally likely beforehand."
by_type(l) = [(v = l[[c[1] == t for c in CANDIDATES]]; maximum(v) + log(mean(exp.(v .- maximum(v))))) for t in keys(TYPES)]

function main()
    rows = []
    for (regime, κ′) in REGIMES_USED
        models = [with_noise(Slider(; κ′), noise(c...)) for c in CANDIDATES]
        climates = climatology.(models)
        for type in keys(TYPES), level in TRUTHS
            m = with_noise(Slider(; κ′), noise(type, level))
            start = climatology(m)
            data = [truth(m, start, N_OBS, i)[2] for i in 1:N]
            loglik = zeros(N_OBS, length(models), N, 2)
            Threads.@threads :greedy for (c, i, s) in vec([(c, i, s) for c in eachindex(models), i in 1:N, s in 1:2])
                r = assimilate(ParticleFilter(PARTICLES), models[c], climates[c], data[i], ΔT, ERR, Xoshiro(1000s + i))
                loglik[:, c, i, s] = r.loglik
            end
            push!(rows, (; regime, type, level, loglik))
            save_results("noise_type"; rows, CANDIDATES, ΔT, ERR)
            say("\n$regime, true noise on $type at $level: share of $N data sets each type wins, (median gap to the best ± scatter between seeds)")
            for k in unique(round.(Int, N_OBS .* (0.25, 0.5, 1)))
                e = [by_type(vec(sum(@view(loglik[1:k, :, i, s]); dims=1))) for i in 1:N, s in 1:2]
                both = [(e[i, 1] + e[i, 2]) / 2 for i in 1:N]
                parts = map(enumerate(keys(TYPES))) do (j, t)
                    scatter = median(abs(-(((e[i, s][j] - e[i, s][argmax(both[i])]) for s in 1:2)...)) / sqrt(2) for i in 1:N)
                    @sprintf("%s %3.0f%% (%.1f ± %.1f)", t, 100mean(argmax(b) == j for b in both), median(maximum(b) - b[j] for b in both), scatter)
                end
                say(@sprintf("  %4.0f t.u.: ", k * ΔT), join(parts, "  "))
            end
        end
    end
end
say(@sprintf("%.0f s", @elapsed main()))
