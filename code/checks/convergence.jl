# Is the time step small enough, and are there enough particles?
# From code/: julia --project --threads=auto checks/convergence.jl   (about 4 min, or name one part)

using SpringSlider, LinearAlgebra, Printf, Random, Statistics
import SpringSlider: ode_flow

function time_step()
    println("step   error over 50 t.u. without noise   share of events with x₁ > 4, noise 0.006 on x₂")
    m = Slider(κ′=0.795)
    X = attractor(m, 40; spacing=7.3)
    reference = [ode_flow(m, x, 50.0) for x in X]
    noisy = Slider(κ′=0.83, σ=(0, 0.006, 0))
    for step in (0.2, 0.1, 0.05, 0.025)
        e = [norm(propagate(m, x, 50.0, Xoshiro(1); step) - r) for (x, r) in zip(X, reference)]
        peaks = Vector{Vector{Float64}}(undef, 200)
        Threads.@threads for i in 1:200
            peaks[i] = slip_events(noisy, X[1], 1500.0, Xoshiro(i); step)[2]
        end
        lo, hi = bootstrap(p -> mean(reduce(vcat, p) .> 4), peaks; n=500)
        @printf("%.3f  median %.1e, largest %.1e        %.4f (%.4f to %.4f)\n", step, median(e), maximum(e), mean(reduce(vcat, peaks) .> 4), lo, hi)
    end
end

function particle_number(; runs=12, Δt=4.0, n=30, burn=10)
    println("\nnoise on x₂  particles  mean log likelihood  change when the seed changes (SD)  runs that lost the truth")
    for level in (0.0, 0.003, 0.012)
        m = Slider(κ′=0.795, σ=(0, level, 0))
        X = attractor(m, 20_000; spacing=2.0)
        y = [(rng = Xoshiro(i); observe(simulate(m, X[1500i], n, Δt, rng)[2:end], 0.1, rng)) for i in 1:runs]
        for particles in (500, 1000, 2000, 4000)
            l = zeros(runs, 2)
            Threads.@threads :greedy for (i, s) in vec([(i, s) for i in 1:runs, s in 1:2])
                l[i, s] = sum(assimilate(ParticleFilter(particles), m, X, y[i], Δt, 0.1, Xoshiro(s)).loglik[burn+1:end])
            end
            @printf("%.3f        %5d      %8.1f             %.1f                                %d\n", level, particles, mean(l),
                std(l[:, 1] - l[:, 2]) / sqrt(2), count(<(-50), l))
            flush(stdout)
        end
    end
end

function model_gap(; runs=12, n=50)
    println("\nData with noise on x₂: log likelihood of a model with noise on x₁ or x₃ minus that of the true one, by data set (scatter between two seeds)")
    types = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    for level in (0.003, 0.012)
        models = [Slider(κ′=0.795, σ=level .* t) for t in types]
        starts = [attractor(m, 20_000; spacing=2.0) for m in models]
        y = [(rng = Xoshiro(i); observe(simulate(models[2], starts[2][1500i], n, 4.0, rng)[2:end], 0.1, rng)) for i in 1:runs]
        for particles in (1000, 2000, 4000)
            l = zeros(3, runs, 2)
            Threads.@threads :greedy for (c, i, s) in vec([(c, i, s) for c in 1:3, i in 1:runs, s in 1:2])
                l[c, i, s] = sum(assimilate(ParticleFilter(particles), models[c], starts[c], y[i], 4.0, 0.1, Xoshiro(s)).loglik)
            end
            for (c, name) in ((1, "x₁"), (3, "x₃"))
                gap = l[c, :, :] - l[2, :, :]
                println(@sprintf("noise %.3f, %d particles, %s: ", level, particles, name), join([@sprintf("%.1f (%.1f)", mean(g), std(g)) for g in eachrow(gap)], "  "))
            end
            flush(stdout)
        end
    end
end

function grid_resolution()
    println("\nWithout noise the density is thin, and the grid needs small cells to follow it (30 observations)")
    m = Slider(κ′=0.795)
    X = attractor(m, 20_000; spacing=2.0)
    path = simulate(m, X[1234], 40, 4.0)[2:end]
    y = observe(path, 0.1, Xoshiro(3))
    report(name, r) = begin
        s = [score(a, b) for (a, b) in zip(r.samples, path)][11:end]
        @printf("%-16s log likelihood %6.1f   x₂ RMSE %.3f, spread %.3f\n", name, sum(r.loglik[11:end]), sqrt(mean(a.error[2]^2 for a in s)), mean(a.sd[2] for a in s))
        flush(stdout)
    end
    report("4000 particles", assimilate(ParticleFilter(4000), m, X, y, 4.0, 0.1, Xoshiro(1)))
    for n in (50, 80, 120, 160)
        g = GridFilter(((-3.2, 6.2, n), (-5.0, 0.8, n), (-4.7, 0.5, n)))
        report("$(n)³ grid", assimilate(g, m, X, y, 4.0, 0.1, Xoshiro(1)))
    end
end

# All four, or the one named: time_step, particle_number, model_gap or grid_resolution
foreach(f -> (f(); flush(stdout)), isempty(ARGS) ? (time_step, particle_number, model_gap, grid_resolution) : (getfield(Main, Symbol(ARGS[1])),))
