# From code/:  julia --project --threads=auto test/runtests.jl     (about 30 s)

using Test, SpringSlider, LinearAlgebra, Random, Statistics, StaticArrays
import SpringSlider: propagate, flow, noise_covariance, noisefree, ienkf_cycle, half, cov3, ode_flow, diffuse!, sample_density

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
        t1 = next_event(PERIODIC, x, 100.0, Xoshiro(1))
        @test 0 < t[1] - t1 < 10                               # crosses the level, then peaks
        @test next_event(PERIODIC, x, 400.0, Xoshiro(1); level=3.0) == Inf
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

    @testset "IEnKF cycle, exact moments" for q in (0.0, 0.05)
        # With an ensemble whose mean and covariance are exact, one cycle on a linear model
        # must give the Kalman answer to rounding error.
        rng = Xoshiro(1)
        B = q * randn(rng, 3, 3)
        m = Linear(SMatrix{3,3}(exp([-0.1 1.0 -0.9; -0.5 -0.1 0.0; 0.2 0.0 -0.3])), SMatrix{3,3}(B * B'))
        x, P, R, n = V3(0.3, -0.2, 0.1), SMatrix{3,3}(Diagonal([0.16, 0.09, 0.04])), 0.05^2, 20
        Z = randn(rng, 3, n)
        Z .-= mean(Z; dims=2)
        E = x .+ half(P) * inv(cholesky(Symmetric(Z * Z')).L) * Z .* sqrt(n - 1)
        for y in (0.1, 0.4, -0.2)
            E, l, _ = ienkf_cycle(IEnKF(n; tol=1e-10), m, E, y, 1.0, R, rng)
            x, P = m.F * x, m.F * P * m.F' + m.Q
            S = P[1, 1] + R
            @test l ≈ -0.5 * ((y - x[1])^2 / S + log(2π * S)) atol = 1e-8
            x, P = x + P[:, 1] * (y - x[1]) / S, P - P[:, 1] * P[1, :]' / S
            @test vec(mean(E; dims=2)) ≈ x atol = 1e-8
            @test cov(E') ≈ P atol = 1e-8
        end
    end

    @testset "grid" begin
        # Through slip events: against particles, where noise keeps the density wide enough for
        # the cells. The two methods share only the model.
        m = Slider(κ′=0.83, σ=(0.08, 0.08, 0.08))
        prior, rng = Prior(V3(0, -0.5, -0.5), V3(0.5, 0.3, 0.3)), Xoshiro(4)
        path = simulate(m, V3(0.2, -0.4, -0.4), 15, 2.0, rng)[2:end]
        y = observe(path, 0.4, rng)
        G = assimilate(GridFilter(((-4.5, 6.5, 80), (-5.5, 2, 80), (-5.2, 1.5, 80)); substep=1.0), m, prior, y, 2.0, 0.4, rng; n_samples=20_000)
        P = assimilate(ParticleFilter(40_000), m, prior, y, 2.0, 0.4, rng)
        @test maximum(x[1] for x in path) > 1
        @test minimum(G.info) > 0.999
        @test sum(G.loglik) ≈ sum(P.loglik) atol = 0.3
        for (a, b) in zip(G.samples, P.samples)
            @test maximum(abs, (mean(a) - mean(b)) ./ std(b)) < 0.2     # 0.24, 0.17, 0.11 at 60³, 80³, 120³
        end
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
