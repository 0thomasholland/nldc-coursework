# From code/:  julia --project --threads=auto test/runtests.jl     (about 30 s)

using Test, SpringSlider, JLD2, LinearAlgebra, Random, Statistics, StaticArrays
import SpringSlider: propagate, flow, noise_covariance, noisefree, half, cov3, ode_flow, diffuse!, sample_density

const PERIODIC, CHAOTIC = Slider(κ′=0.83), Slider(κ′=0.795)

"Linear model with an exact solution, dx = Ax dt + σ dW, for checking the filters."
struct Linear
    F::SMatrix{3,3,Float64,9}
    Q::SMatrix{3,3,Float64,9}
end
function Linear(A, σ, T)
    M = exp([-A Diagonal(σ .^ 2); zeros(3, 3) A'] * T)       # Van Loan (1978)
    F = M[4:6, 4:6]'
    return Linear(F, F * M[1:3, 4:6])
end
propagate(m::Linear, x::V3, T, rng::AbstractRNG; kw...) = m.F * x + half(m.Q) * V3(randn(rng), randn(rng), randn(rng))
flow(m::Linear, x, T) = m.F * x
noise_covariance(m::Linear, x::V3, T) = m.Q
noisefree(::Linear) = false

"Exact answer for `Linear`: means, standard deviations and log likelihoods."
function kalman(m::Linear, prior, y, R)
    x, P, H = prior.mean, SMatrix{3,3}(Diagonal(prior.sd .^ 2)), SA[1.0 0 0]
    out = (mean=V3[], sd=V3[], loglik=Float64[])
    for yk in y
        x, P = m.F * x, m.F * P * m.F' + m.Q
        S = (H*P*H')[1] + R
        push!(out.loglik, -0.5 * ((yk - x[1])^2 / S + log(2π * S)))
        K = P * H' / S
        x, P = x + V3(K * (yk - x[1])), P - K * H * P
        push!(out.mean, x); push!(out.sd, sqrt.(diag(P)))
    end
    return out
end

@testset "SpringSlider" begin
    @testset "Jacobian" for m in (Slider(κ′=0.8544, ν=0.0), CHAOTIC), x in attractor(m, 4; spacing=17.0)
        e(k) = 1e-6 * V3(ntuple(==(k), 3))
        @test jacobian(x, m) ≈ hcat([(drift(x + e(k), m) - drift(x - e(k), m)) / 2e-6 for k in 1:3]...) rtol = 1e-6
    end

    @testset "propagation" begin
        for m in (PERIODIC, CHAOTIC), x in attractor(m, 3; spacing=31.0)
            @test propagate(m, x, 50.0, Xoshiro(1)) ≈ ode_flow(m, x, 50.0) atol = 2e-4
        end
        # Noise of the right size: compare the spread with the linearised covariance.
        m = with_noise(PERIODIC, (1e-4, 2e-4, 3e-4))
        x = attractor(PERIODIC, 1)[1]
        xs = propagate!(fill(x, 20_000), m, 5.0, Xoshiro(2))
        @test cov3(xs) ≈ noise_covariance(m, x, 5.0) rtol = 0.05
        # Same answer for any number of threads.
        @test propagate!(fill(x, 200), m, 1.0, Xoshiro(3)) == propagate!(fill(x, 200), m, 1.0, Xoshiro(3))
    end

    @testset "slip events" begin
        x = attractor(PERIODIC, 1)[1]
        t, peaks, _ = slip_events(PERIODIC, x, 400.0, Xoshiro(1))
        @test maximum(peaks) - minimum(peaks) < 0.01          # one kind of event
        @test std(diff(t)) < 0.1
        @test length(peaks) in 9:11
    end

    @testset "chaos" begin
        λ, se = lyapunov(Slider(κ′=0.8544, ν=0.0); T=4000.0, tol=1e-8)
        @test λ[1] ≈ 0.0046 atol = 4se[1]                     # the report: 0.0046 ± 0.0002
        @test λ[3] ≈ -0.081 atol = 0.002
        λ, se = lyapunov(PERIODIC; T=2000.0, tol=1e-8)
        @test λ[1] ≈ 0 atol = 0.003
        @test kaplan_yorke([0.0046, 0.0, -0.081]) ≈ 2.0568 atol = 1e-3
        rng = Xoshiro(1)
        ε = exp10.(range(-2.5, -1.0; length=16))
        dim(make; theiler=1) = dimension_jackknife(ε, correlation_counts([make() for _ in 1:8], ε; theiler)..., 1:16)[1]
        @test dim(() -> [V3(rand(rng), 0, 0) for _ in 1:20_000]) ≈ 1 atol = 0.06
        @test dim(() -> [V3(rand(rng), rand(rng), 0) for _ in 1:40_000]) ≈ 2 atol = 0.08
    end

    @testset "filters against the exact answer for a linear model" begin
        T, R = 1.0, 0.05^2
        A = [-0.1 1.0 -0.9; -0.5 -0.1 0.0; 0.2 0.0 -0.3]
        prior = Prior(V3(0.3, -0.2, 0.1), V3(0.4, 0.4, 0.4))
        for σ in ([0.0, 0.1, 0.0], [0.05, 0.05, 0.1])
            m = Linear(A, σ, T)
            rng = Xoshiro(5)
            path = simulate(m, rand(rng, prior), 40, T, rng)[2:end]
            y = observe(path, sqrt(R), rng)
            exact = kalman(m, prior, y, R)
            for (f, tol) in ((ParticleFilter(40_000), 0.05), (IEnKF(400), 0.15))
                r = assimilate(f, m, prior, y, T, sqrt(R), Xoshiro(6))
                # Errors in units of the exact posterior spread
                off = [(mean(s) - μ) ./ sd for (s, μ, sd) in zip(r.samples, exact.mean, exact.sd)]
                ratio = [std(s) ./ sd for (s, sd) in zip(r.samples, exact.sd)]
                @test sqrt(mean(sum(abs2, o) / 3 for o in off)) < tol
                @test mean(ratio) ≈ ones(3) atol = 0.05
                @test sum(r.loglik) ≈ sum(exact.loglik) atol = 1.5
            end
        end
    end

    @testset "grid" begin
        # The submitted code's filter, at its own setting (ν = 0, 50³, ten substeps of 0.4)
        D = load(joinpath(@__DIR__, "data", "submitted_filter.jld2"))
        g, m = GridFilter(D["axes"]; substep=0.4), Slider(κ′=0.8544, ν=0.0)
        z = Float64[]
        x1 = D["x_true"][1, :]
        assimilate(g, m, Prior(zero(V3), V3(1.5, 1.5, 1.5)), D["y_obs"], 4.0, 0.05, Xoshiro(1); n_samples=1,
            on_posterior=p -> ((μ, s) = moments(p, g); push!(z, (x1[length(z)+1] - μ[1]) / s[1])))
        @test z ≈ D["z_scores"] atol = 1e-4
        # Noise kernel: right variance, mass kept
        g = GridFilter(((-3, 6, 60), (-5, 1, 50), (-4.5, 0.5, 50)))
        p = density(g, Prior(V3(0, -1, -1), V3(0.6, 0.5, 0.5)))
        s0 = moments(p, g)[2]
        diffuse!(p, similar(p), g, V3(0.3, 0.02, 0.0), 2.0)
        @test moments(p, g)[2] .^ 2 ≈ s0 .^ 2 + V3(0.18, 0.0008, 0) rtol = 1e-3
        xs = sample_density(p, g, 100_000, Xoshiro(1))
        @test mean(xs) ≈ moments(p, g)[1] atol = 0.01
    end

    @testset "scores" begin
        rng = Xoshiro(1)
        @test crps(randn(rng, 100_000), 0.0) ≈ (sqrt(2) - 1) / sqrt(π) atol = 0.01       # standard normal
        @test rank_of(1:9, 5.5) ≈ 0.55
    end
end
