# How well do the filters recover the state and forecast from it, and does it matter whether
# the model behind them includes the noise? Every filter sees the same truths and observations.

include("common.jl")

const N = pick(3, 10, 100)
const N_OBS = pick(30, 50, 100)
const BURN = pick(10, 25, 50)            # observations left out of the scores
const PARTICLES = pick(1000, 4000, 4000)
const MEMBERS = 500                      # ensemble size of the forecasts
const LEADS = pick(10, 25, 50)           # forecast length, in steps of ΔT
const T_EVENT = 200.0                    # the next event is due within one cycle, about 42
const SCENARIOS = pick([(:x2, 1.0)], [(:x2, 0.0), (:x2, 1.0)],
    [(:x2, 0.0), (:x2, 1 / 4), (:x2, 1 / 2), (:x2, 1.0), (:x1, 1.0), (:x3, 1.0), (:x23, 1.0)])
const REGIMES_USED = pick(REGIMES[1:1], REGIMES[1:1], REGIMES)
const FILTERS = ("particles" => ParticleFilter(PARTICLES), "IEnKF" => IEnKF(50))

function one_run(filter, model, climate, path, y, future, seed)
    rng = Xoshiro(seed)
    r = assimilate(filter, model, climate, y, ΔT, ERR, rng)
    states = [score(s, x) for (s, x) in zip(r.samples, path)][BURN+1:end]
    members = rand(rng, r.samples[end], MEMBERS)
    leads = [score(s, x) for (s, x) in zip(forecast(model, members, LEADS, ΔT, rng), future.path)]
    # Members with no event in time count as one at T_EVENT
    event = [min(next_event(model, x, T_EVENT, rng), T_EVENT) for x in members]
    return (; states, leads, event_error=median(event) - future.event, event_crps=crps(event, future.event), loglik=r.loglik)
end

"Mean over replicates of a per-replicate number, with its interval."
function summary(v)
    lo, hi = bootstrap(mean, v)
    return @sprintf("%.3f (%.3f to %.3f)", mean(v), lo, hi)
end

function main()
    rows = []
    for (regime, κ′) in REGIMES_USED, (type, share) in SCENARIOS
        quiet = Slider(; κ′)
        m = with_noise(quiet, noise(type, share * GUALANDI))
        true_climate = climatology(m)
        data = map(1:N) do i
            path, y = truth(m, true_climate, N_OBS, i)
            # The future and the event time come from the same path
            seed = Xoshiro(10_000 + i)
            event = min(next_event(m, path[end], T_EVENT, copy(seed)), T_EVENT)
            (; path, y, future=(; path=simulate(m, path[end], LEADS, ΔT, seed)[2:end], event))
        end
        say("\n$regime, noise on $type at $share of Gualandi's level. $N replicates, x₂ scores")
        reference = [mean(crps([x[1] for x in true_climate[1:20:end]], f[1]) for f in d.future.path) for d in data]
        for (knows, model) in (share == 0 ? (true => m,) : (true => m, false => quiet)), (name, filter) in FILTERS
            climate = climatology(model)
            runs = Vector{Any}(undef, N)
            Threads.@threads :greedy for i in 1:N
                runs[i] = one_run(filter, model, climate, data[i].path, data[i].y, data[i].future, 20_000 + i)
            end
            push!(rows, (; regime, type, share, knows, filter=name, runs, reference))
            say(@sprintf("  %-9s %-15s CRPS %s  RMSE %.3f  spread %.3f  event time CRPS %s", name, knows ? "with noise" : "without noise",
                summary([mean(s.crps[2] for s in r.states) for r in runs]),
                sqrt(mean(s.error[2]^2 for r in runs for s in r.states)), sqrt(mean(s.sd[2]^2 for r in runs for s in r.states)),
                summary([r.event_crps for r in runs])))
        end
    end
    save_results("filters"; rows, ΔT, ERR)
end
say(@sprintf("%.0f s", @elapsed main()))
