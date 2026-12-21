"""
Replicated forecast experiment: does noise on the slow variables shorten forecasts?

The report compared one realisation per case. Here every replicate draws a random
start on the attractor, and all cases share that start and the observation noise, so
that differences can be taken in pairs. Reports how often the experiment is valid
(truth stays on the grid, filter does not restart) next to the forecast scores.

A second part leaves the filter out: it times how long noise alone takes to separate a
path from its noise-free twin. That tests the physical claim without the grid.

Usage, from code/:  julia --project --threads=auto replicates.jl [n_replicates] [n_grid] [part]
Defaults: 60 replicates on a 50³ grid, both parts (`forecast` and `twins`), which takes
about five minutes on a laptop. Writes data/replicates_<part>.jld2 and .txt.
"""

using JLD2, Random, Statistics, Printf, StaticArrays
include("src/SpringSlider.jl")
using .SpringSlider
include("params.jl")

const N_REP = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 60
const N_AXIS = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : N_GRID
const N_OBS = 40            # 400 t.u. of assimilation, five large slip events
const LEAD = 300            # forecast length, steps of 1 t.u.
const N_SUB = 3             # sub-steps per 10 t.u. observation interval
const DT = 5e-4             # Euler–Heun step
const N_BOOT = 4000
const N_REP_TWIN = 2N_REP
const N_TWIN = 600        # length of the twin runs, t.u.
const TWIN_MASKS = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1))
const PART = length(ARGS) >= 3 ? ARGS[3] : "both"   # "forecast", "twins" or "both"
PART in ("forecast", "twins", "both") || error("part must be forecast, twins or both")

const X = load(joinpath(@__DIR__, "data", "deterministic.jld2"))["x"]
const SD = vec(std(X; dims=2))
const X1_MEAN, X1_SD = mean(X[1, :]), SD[1]
const NODES = make_grid(X'; n_per_axis=N_AXIS, margin=GRID_MARGIN)[1:3]
const BOUNDS = SpringSlider.grid_bounds(NODES...)

# Noise is set relative to the attractor's standard deviation in each variable, so
# that a given level means the same for each. `report` repeats the report's setting.
rel(s, mask) = SVector{3}(s .* SD .* mask)
const CASES = vcat(
    [(name="no noise", σ=SVector(0.0, 0.0, 0.0), ν=0.0)],
    [(name="$v, $(round(100s, sigdigits=1))%", σ=rel(s, m), ν=0.0) for s in (1e-4, 3e-4, 1e-3)
     for (v, m) in (("x1", (1, 0, 0)), ("x2+x3", (0, 1, 1)))],
    [(name="report x1", σ=SVector(σ_SDE, 0.0, 0.0), ν=ν_RAD),
     (name="report x2+x3", σ=SVector(0.0, σ_SDE_X23, σ_SDE_X23), ν=ν_RAD)])

"Euler–Heun path of the SDE with independent additive noise, saved every 1 t.u.; NaN after a blow-up."
function sde_path(u0, n_save, σ, ν, rng)
    p = make_params(; ν)
    out = fill(NaN, 3, n_save + 1)
    u = SVector{3}(u0)
    out[:, 1] = u
    x1_max = u[1]
    for i in 1:n_save
        for _ in 1:round(Int, 1 / DT)
            dW = sqrt(DT) .* σ .* SVector(randn(rng), randn(rng), randn(rng))
            f1 = ode_static(u, p, 0.0)
            u += 0.5 * DT * (f1 + ode_static(u + DT * f1 + dW, p, 0.0)) + dW
            (isfinite(u[1]) && u[1] < 12) || return out, Inf
            x1_max = max(x1_max, u[1])
        end
        out[:, i+1] = u
    end
    return out, x1_max
end

on_grid(x) = SpringSlider.in_grid_bounds(x[1], x[2], x[3], BOUNDS)

function run_case(case, i_start, seed, map_obs, map_lead)
    path, _ = sde_path(X[:, i_start], 10N_OBS + LEAD, case.σ, case.ν, MersenneTwister(seed))
    blew_up = any(isnan, path)
    off_grid = blew_up || any(!on_grid, eachcol(path))
    blew_up && return (; blew_up, off_grid, restarts=0, z=fill(NaN, N_OBS), m=fill(NaN, LEAD), s=fill(NaN, LEAD), x=path[1, end-LEAD+1:end])

    noise = randn(MersenneTwister(seed + 1), N_OBS)      # same for every case
    p = gaussian_prior(NODES..., [0.0, 0.0, 0.0], σ_PRIOR)
    q = similar(p)
    restarts, z = 0, zeros(N_OBS)
    for n in 1:N_OBS
        kept = Inf
        for _ in 1:N_SUB
            kept = min(kept, transport!(q, p, map_obs, NODES...))
            p, q = q, p
        end
        if kept < MIN_STEP_MASS
            restarts += 1
            p = gaussian_prior(NODES..., [0.0, 0.0, 0.0], σ_PRIOR)
        end
        x1 = path[1, 10n+1]
        analysis_step!(q, p, NODES..., x1 + σ_OBS * noise[n], σ_OBS)
        p, q = q, p
        μ, v = posterior_mean_var(p, NODES...)
        z[n] = (x1 - μ[1]) / sqrt(max(v[1], 1e-12))
    end
    m, s = zeros(LEAD), zeros(LEAD)
    for l in 1:LEAD
        transport!(q, p, map_lead, NODES...)
        p, q = q, p
        μ, v = posterior_mean_var(p, NODES...)
        m[l], s[l] = μ[1], sqrt(max(v[1], 0.0))
    end
    return (; blew_up, off_grid, restarts, z, m, s, x=path[1, end-LEAD+1:end])
end

"Time for a noisy path to separate from its noise-free twin: 21-step rolling mean of |Δx₁| above the
attractor standard deviation of x₁. A blow-up counts as separation."
function separation_time(u0, σ, ν, seed, n)
    noisy, _ = sde_path(u0, n, σ, ν, MersenneTwister(seed))
    quiet, _ = sde_path(u0, n, SVector(0.0, 0.0, 0.0), ν, MersenneTwister(seed))
    d = abs.(noisy[1, :] .- quiet[1, :])
    n_ok = something(findfirst(isnan, d), n + 2) - 1      # finite steps before any blow-up
    ds = [mean(d[max(1, i - 10):min(n_ok, i + 10)]) for i in 1:n_ok]
    return min(something(findfirst(>(X1_SD), ds), n_ok + 1), n + 1) - 1
end

"First lead at which the 21-step rolling mean of |z| reaches 1.5 (the report's skill horizon)."
function skill_horizon(r)
    z = abs.(r.m .- r.x) ./ max.(r.s, 1e-6)
    zs = [mean(z[max(1, i - 10):min(end, i + 10)]) for i in eachindex(z)]
    return something(findfirst(>=(1.5), zs), LEAD)
end

"First lead at which the forecast RMSE over replicates, smoothed over 21 steps, exceeds that of the attractor mean."
function climate_horizon(rs)
    mse(f) = [mean((f(r, l) - r.x[l])^2 for r in rs) for l in 1:LEAD]
    d = mse((r, l) -> r.m[l]) .- mse((r, l) -> X1_MEAN)
    ds = [mean(d[max(1, i - 10):min(end, i + 10)]) for i in 1:LEAD]
    return something(findfirst(>(0), ds), LEAD)
end

function boot_ci(stat, n; rng=MersenneTwister(7), reps=N_BOOT)
    return quantile([stat(rand(rng, 1:n, n)) for _ in 1:reps], [0.025, 0.975])
end

function forecast_part()
    map_obs = build_flow_map(NODES..., make_params(), 10.0 / N_SUB)
    map_lead = build_flow_map(NODES..., make_params(), 1.0)
    starts = rand(MersenneTwister(20261221), WARMUP_IDX:size(X, 2), N_REP)
    jobs = [(c, r) for c in eachindex(CASES), r in 1:N_REP]
    results = Matrix{Any}(undef, size(jobs))
    Threads.@threads for J in shuffle(MersenneTwister(1), vec(collect(CartesianIndices(jobs))))
        c, r = jobs[J]
        results[J] = run_case(CASES[c], starts[r], 10_000 * r, map_obs, map_lead)
    end

    out = open(joinpath(@__DIR__, "data", "replicates_forecast.txt"), "w")
    say(args...) = (println(args...); println(out, args...))
    say("$N_REP replicates per case, $(N_AXIS)³ grid, $N_OBS observations 10 t.u. apart, σ_obs = $σ_OBS")
    say("valid = truth stays on the grid throughout and the filter never restarts")
    say(rpad("case", 14), "  blew up  off grid  restarted  valid | filter z-std  skill horizon [95% CI]  beats climatology to")
    valid = [!r.off_grid && r.restarts == 0 for r in results]
    for (c, case) in enumerate(CASES)
        rs, ok = results[c, :], valid[c, :]
        good = [r for r in rs if !r.blew_up]
        head = @sprintf("%-14s  %6.0f%%  %7.0f%%  %8.0f%%  %4.0f%%", case.name, 100mean(r.blew_up for r in rs),
            100mean(r.off_grid for r in rs), 100mean(r.restarts > 0 for r in rs), 100mean(ok))
        for (label, set) in (("all finite", good), ("valid only", rs[ok]))
            length(set) < 10 && (say(head, " | $label: only $(length(set)) runs"); continue)
            h = skill_horizon.(set)
            ci = boot_ci(i -> mean(h[i]), length(h))
            say(head, @sprintf(" | %s (%d): z-std %.2f, skill %.0f [%.0f, %.0f], climatology %d", label, length(set),
                median(std(r.z) for r in set), mean(h), ci..., climate_horizon(set)))
        end
    end
    say("\nPaired difference in skill horizon, x1 noise minus x2+x3 noise (positive: slow noise hurts more)")
    for c in 2:2:length(CASES), (label, keep) in (("all finite", [!results[c, r].blew_up && !results[c+1, r].blew_up for r in 1:N_REP]),
        ("valid only", valid[c, :] .& valid[c+1, :]))
        d = [skill_horizon(results[c, r]) - skill_horizon(results[c+1, r]) for r in 1:N_REP if keep[r]]
        length(d) < 10 && (say("  $(CASES[c].name) vs $(CASES[c+1].name), $label: only $(length(d)) pairs"); continue)
        ci = boot_ci(i -> mean(d[i]), length(d))
        say(@sprintf("  %s vs %s, %s: %+.0f t.u. [%.0f, %.0f], n = %d", CASES[c].name, CASES[c+1].name, label, mean(d), ci..., length(d)))
    end
    close(out)
    jldsave(joinpath(@__DIR__, "data", "replicates_forecast.jld2"); starts, n_axis=N_AXIS,
        names=[c.name for c in CASES], σ=[collect(c.σ) for c in CASES], ν=[c.ν for c in CASES],
        blew_up=[r.blew_up for r in results], off_grid=[r.off_grid for r in results],
        restarts=[r.restarts for r in results], z_std=[std(r.z) for r in results], horizon=skill_horizon.(results))
end

"Noise at the same fraction s of each variable's standard deviation, or, for s = nothing, the report's σ = 0.01 in each."
level(s, mask) = isnothing(s) ? SVector{3}(σ_SDE .* mask) : rel(s, mask)

function twin_part()
    out = open(joinpath(@__DIR__, "data", "replicates_twins.txt"), "w")
    say(args...) = (println(args...); println(out, args...))
    say("Median time (t.u., at most $N_TWIN) for noise alone to separate a path from its noise-free twin")
    say("$N_REP_TWIN random starts. Difference: x1 noise minus x2+x3 noise, paired, mean [95% CI]")
    starts = rand(MersenneTwister(5), WARMUP_IDX:size(X, 2), N_REP_TWIN)
    settings = [(ν, s) for ν in (0.0, ν_RAD) for s in (0.001, 0.003, 0.01, nothing)]
    times = fill(-1, N_REP_TWIN, length(TWIN_MASKS), length(settings))
    Threads.@threads for J in shuffle(MersenneTwister(1), vec(collect(CartesianIndices(times))))
        r, k, i = Tuple(J)
        ν, s = settings[i]
        times[J] = separation_time(X[:, starts[r]], level(s, TWIN_MASKS[k]), ν, 77_000 + r, N_TWIN)
    end
    for (i, (ν, s)) in enumerate(settings)
        T = times[:, :, i]
        all(>=(0), T) || error("separation times were not filled in")
        d = T[:, 1] .- T[:, 4]
        ci = boot_ci(j -> mean(d[j]), N_REP_TWIN)
        name = isnothing(s) ? "σ = 0.01" : "$(100s)% of SD"
        say(@sprintf("  ν = %.0e, %-12s: x1 %3.0f, x2 %3.0f, x3 %3.0f, x2+x3 %3.0f; difference %+.0f [%.0f, %.0f]",
            ν, name, (median(T[:, k]) for k in 1:4)..., mean(d), ci...))
    end
    close(out)
    jldsave(joinpath(@__DIR__, "data", "replicates_twins.jld2"); starts, times,
        ν=[x[1] for x in settings], level=[isnothing(x[2]) ? NaN : x[2] for x in settings], masks=collect(TWIN_MASKS))
end

PART in ("forecast", "both") && forecast_part()
PART in ("twins", "both") && twin_part()
