# Checks on the density transport, the filter and the saved results.
# Usage, from code/:  julia --project --threads=auto test/runtests.jl
# Takes about a minute. Writes nothing.

using Test, JLD2, LinearAlgebra, Random, Statistics, StaticArrays
using DifferentialEquations

include("../src/SpringSlider.jl")
using .SpringSlider
include("../params.jl")

const DATA = joinpath(@__DIR__, "..", "data")
const p = make_params()
const det_run = load(joinpath(DATA, "deterministic.jld2"))
const X = det_run["x"]
const GRID = make_grid(X'; n_per_axis=N_GRID, margin=GRID_MARGIN)[1:3]

"Integrate the augmented system from x: returns the end point and logJ."
flow(rhs, x, T) = solve(ODEProblem(rhs, SVector(x[1], x[2], x[3], 0.0), (0.0, T), p),
    Vern9(); abstol=1e-12, reltol=1e-12, save_everystep=false, verbose=false).u[end]

"log|det| of the flow's derivative by central differences."
function logdet_fd(rhs, x, T; h=1e-5)
    e = Matrix(1.0I, 3, 3)
    D = hcat([(flow(rhs, x .+ h .* e[:, k], T)[1:3] .- flow(rhs, x .- h .* e[:, k], T)[1:3]) ./ 2h for k in 1:3]...)
    return log(abs(det(D)))
end

@testset "SpringSlider" begin
    @testset "Jacobian and trace, ν = $ν" for ν in (0.0, 1e-3)
        q = make_params(; ν)
        for i in (1000, 200_000, 400_000)
            x, h = X[:, i], 1e-6
            D = hcat([(ode_static(SVector{3}(x .+ h .* (1:3 .== k)), q, 0.0) .-
                       ode_static(SVector{3}(x .- h .* (1:3 .== k)), q, 0.0)) ./ 2h for k in 1:3]...)
            @test jacobian_f(x, q) ≈ D rtol = 1e-6
            @test trace_jac(x, q) ≈ tr(D) atol = 1e-6
        end
    end

    @testset "logJ is log|det ∂Φ⁻¹/∂x|" for T in (0.4, 4.0), i in (3150, 200_000)
        @test flow(aug_backward_static, X[:, i], T)[4] ≈ logdet_fd(aug_backward_static, X[:, i], T) atol = 1e-5
        @test flow(aug_forward_static, X[:, i], T)[4] ≈ logdet_fd(aug_forward_static, X[:, i], T) atol = 1e-5
    end

    @testset "transport moves a density the right way" begin
        i, T = 2900, 4.0   # between events, where almost no sample blows up
        blob = gaussian_prior(GRID..., X[:, i], 0.25)
        fwd = similar(blob)
        mass = predict_step!(fwd, blob, GRID..., p, T)
        @test mass ≈ 1 atol = 0.01
        bwd = reanalysis(blob, GRID..., p, T; n_steps=1)
        # Reference: move samples of the same blob with the ODE.
        rng = MersenneTwister(1)
        pts = [X[:, i] .+ 0.25 .* randn(rng, 3) for _ in 1:4000]
        filter!(x -> all(rhs -> all(isfinite, flow(rhs, x, T)) && flow(rhs, x, T)[1] < 3, (aug_forward_static, aug_backward_static)), pts)
        for (dens, rhs) in ((fwd, aug_forward_static), (bwd, aug_backward_static))
            ref = mean(flow(rhs, x, T)[1:3] for x in pts)
            @test abs(ref[2] - X[2, i]) > 0.15   # the blob really moved
            @test posterior_mean_var(dens, GRID...)[1] ≈ ref atol = 0.03
        end
    end

    @testset "filter reproduces the saved deterministic run" begin
        B = load(joinpath(DATA, "bayes_det.jld2"))
        r = run_assimilation(B["t_obs"], B["y_obs"], B["x_true_obs"], B["t_obs"][1] - DT_OBS_BAYES,
            GRID..., p; DT_OBS=DT_OBS_BAYES, σ_obs=σ_OBS, n_substeps=N_SUBSTEPS, σ_prior=σ_PRIOR,
            log_fn=identity)
        @test r.skill ≈ B["skill_det"] atol = 1e-6
        @test r.z_scores ≈ B["z_scores_det"] atol = 1e-6
        @test r.z_scores_smooth ≈ B["z_scores_smooth_det"] atol = 1e-6
        @test r.min_mass > 0.1
    end

    @testset "Correlation dimension on sets of known dimension" begin
        rng = MersenneTwister(1)
        ε = exp10.(range(-2.5, -1.0; length=16))
        dim(make; theiler=1) = dimension_jackknife(ε, correlation_counts([make() for _ in 1:8], ε; theiler)..., 1:16)
        d, _ = dim(() -> [SVector(rand(rng), 0.0, 0.0) for _ in 1:20_000])
        @test d ≈ 1 atol = 0.06                           # edges lower it slightly
        d, _ = dim(() -> [SVector(rand(rng), rand(rng), 0.0) for _ in 1:40_000])
        @test d ≈ 2 atol = 0.08
        function henon()                                  # Grassberger & Procaccia (1983): 1.21–1.25
            u = SVector(0.1rand(rng), 0.1rand(rng), 0.0)
            step(u) = SVector(1 - 1.4u[1]^2 + u[2], 0.3u[1], 0.0)
            for _ in 1:100; u = step(u); end
            return [u = step(u) for _ in 1:40_000]
        end
        d, _ = dim(henon; theiler=20)
        @test 1.17 < d < 1.27
    end
end
