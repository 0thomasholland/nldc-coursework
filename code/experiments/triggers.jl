# What triggers a large slip event? Waiting time until x₁ first passes `LARGE`, by type and
# level of noise. No filter is involved. Without noise neither regime gets that far.

include("common.jl")

const LARGE = 5.0
const LEVELS = GUALANDI .* (1 / 8, 1 / 4, 1 / 2, 3 / 4, 1)
const N = pick(8, 40, 200)
const T_MAX = pick(1000.0, 5000.0, 50_000.0)

function main()
    rows = []
    for (regime, κ′) in REGIMES
        m0 = Slider(; κ′)
        starts = climatology(m0)
        quiet = maximum(x -> slip_events(m0, x, T_MAX, Xoshiro(0))[2] |> maximum, starts[1:2500:20_000])
        say(@sprintf("\n%s, κ′ = %.3f. Largest peak without noise: %.2f", regime, κ′, quiet))
        say("noise  level    reached  mean waiting time (95% interval)")
        for type in keys(TYPES), level in LEVELS
            m = with_noise(m0, noise(type, level))
            waits = zeros(N)
            Threads.@threads :dynamic for i in 1:N
                rng = Xoshiro(i)
                waits[i] = next_event(m, rand(rng, starts), T_MAX, rng; level=LARGE)
            end
            # Mean of an exponential distribution when runs stop at T_MAX
            mean_wait(w) = sum(min.(w, T_MAX)) / count(isfinite, w)
            lo, hi = any(isfinite, waits) ? bootstrap(mean_wait, waits) : (NaN, NaN)
            push!(rows, (; regime, κ′, type, level, waits, mean=mean_wait(waits), lo, hi))
            say(@sprintf("%-5s  %.4f  %3d/%-3d  %8.0f (%.0f to %.0f)", type, level, count(isfinite, waits), N, mean_wait(waits), lo, hi))
        end
    end
    save_results("triggers"; rows, LARGE, T_MAX)
end
say(@sprintf("%.0f s", @elapsed main()))
