# Which stiffnesses are chaotic at ν = 0.005? Largest Lyapunov exponent from three starts and
# the range of slip peaks. From code/: julia --project --threads=auto checks/regimes.jl   (about 1 min)

using SpringSlider, Printf, Random

function main(; κs=0.78:0.0025:0.8325, T=6000.0)
    starts = (V3(0.05, 0, 0), V3(0.35, 0.1, -0.2), V3(0.65, 0.2, -0.4))
    λ = Matrix{NTuple{2,Float64}}(undef, 3, length(κs))
    Threads.@threads :greedy for (i, j) in vec([(i, j) for i in 1:3, j in eachindex(κs)])
        exponents, se = lyapunov(Slider(κ′=κs[j]); T, transient=3000.0, x0=starts[i], tol=1e-8)
        λ[i, j] = exponents[1], se[1]
    end
    println("κ′       largest exponent ± SE, three starts          different peaks   range of peaks")
    for (j, κ′) in enumerate(κs)
        m = Slider(; κ′)
        _, peaks, _ = slip_events(m, propagate(m, starts[1], 5000.0, Xoshiro(1)), 3000.0, Xoshiro(1))
        @printf("%.4f  %s  %2d of %d   %.2f to %.2f\n", κ′, join([@sprintf("%+.4f ± %.4f", l...) for l in λ[:, j]], "  "),
            length(unique(round.(peaks; digits=2))), length(peaks), extrema(peaks)...)
    end
end
main()
