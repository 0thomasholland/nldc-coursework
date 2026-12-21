# Settings shared by the experiments. Usage: julia --project --threads=auto experiments/<name>.jl [smoke|trial|full]

using SpringSlider, JLD2, Printf, Random, Statistics

const SIZE = isempty(ARGS) ? "smoke" : ARGS[1]
SIZE in ("smoke", "trial", "full") || error("size must be smoke, trial or full")
pick(smoke, trial, full) = Dict("smoke" => smoke, "trial" => trial, "full" => full)[SIZE]

# Chosen from checks/regimes.jl. Both are at the default damping, ν = 0.005.
const REGIMES = ("chaotic" => 0.795, "periodic" => 0.83)

# Gualandi et al. (2023) add noise to shear stress at half the spread of their data, which is
# 0.009 to 0.015 in their non-dimensional units, depending on the normal stress.
const GUALANDI = 0.012

# Each type has the same total variance.
const TYPES = (x1=(1, 0, 0), x2=(0, 1, 0), x3=(0, 0, 1), x23=(0, 1, 1) ./ sqrt(2))
noise(type, level) = level .* Float64.(TYPES[type])

const ΔT = 4.0          # time between observations
const ERR = 0.1         # observation error of x₁

"States from the long-run behaviour of a model: the starting distribution of every filter, and the reference forecast."
climatology(m; n=20_000) = attractor(m, n; spacing=2.0, transient=1000.0)

"A true path of `n` observation times from a random start, and its observations. Same seed, same start and errors."
function truth(m, start, n, seed)
    rng = Xoshiro(seed)
    x = propagate(m, rand(rng, start), 200.0, rng)
    path = simulate(m, x, n, ΔT, rng)[2:end]
    return path, observe(path, ERR, rng)
end

function save_results(name; results...)
    dir = mkpath(joinpath(@__DIR__, "..", "results", SIZE == "full" ? "" : SIZE))
    jldsave(joinpath(dir, "$name.jld2"); results...)
end

say(args...) = (println(args...); flush(stdout))
