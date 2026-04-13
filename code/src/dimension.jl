

using NearestNeighbors

# ---------------------------------------------------------------------------
# Correlation dimension (Grassberger-Procaccia 1983)
# ---------------------------------------------------------------------------

"""
    autocorr_zero(x; max_lag=nothing) -> Int

Return the lag (in samples) at which the normalised autocorrelation of `x`
first crosses zero.  Used to set the Theiler window.
"""
function autocorr_zero(x; max_lag=nothing)
    n = length(x)
    max_lag = isnothing(max_lag) ? n ÷ 2 : max_lag
    x̄ = mean(x)
    xc = x .- x̄
    var_x = dot(xc, xc)
    for lag in 1:max_lag
        acf = dot(@view(xc[1:n-lag]), @view(xc[lag+1:n])) / var_x
        acf < 0 && return lag
    end
    return max_lag
end

"""
    theiler_window(x, dt=0.1) -> Int

Return the Theiler window in samples from the first zero of the
autocorrelation of `x`.
"""
theiler_window(x, dt=0.1) = autocorr_zero(x)

"""
    correlation_dimension(traj, ε_vals; theiler=0, n_pairs_max=5_000_000)
    -> (d₂, logC, logε, slope_region)

Estimate the correlation dimension using the Grassberger-Procaccia algorithm.

Arguments:
- `traj`: matrix (n_points × 3) of trajectory points (post-transient, subsampled)
- `ε_vals`: vector of radii at which to evaluate C(ε)
- `theiler`: Theiler window in samples (pairs with |i-j| < theiler are excluded)

Returns:
- `d₂`: estimated correlation dimension (slope in log-log scaling region)
- `logC`: log₁₀(C(ε))
- `logε`: log₁₀(ε)
- `slope_region`: indices of the identified scaling region
"""
function correlation_dimension(traj, ε_vals; theiler=0, n_subsample=5000)
    n = size(traj, 1)
    # Subsample if needed
    if n > n_subsample
        idx = round.(Int, LinRange(1, n, n_subsample))
        traj = traj[idx, :]
        n = n_subsample
    else
        idx = 1:n
    end

    n_ε = length(ε_vals)
    ε_max = maximum(ε_vals)

    # KDTree expects points as columns
    tree = KDTree(traj')

    # Per-point accumulators (thread-safe: each iteration writes only to C_all[i])
    C_all = [zeros(Int, n_ε) for _ in 1:n]

    prog_dim = Progress(n, 1, "  Correlation dim: ")
    Threads.@threads for i in 1:n
        neighbors = inrange(tree, traj[i, :], ε_max)

        @inbounds for j in neighbors
            # Count pairs only once (i < j) and apply Theiler window
            if j > i && abs(idx[i] - idx[j]) >= theiler
                d = 0.0
                for k in axes(traj, 2)
                    d += (traj[i, k] - traj[j, k])^2
                end
                d = sqrt(d)

                for iε in 1:n_ε
                    if d < ε_vals[iε]
                        C_all[i][iε] += 1
                    end
                end
            end
        end
        next!(prog_dim)
    end

    C = Float64.(sum(C_all))

    # O(1) or O(n log n) pair count — replaces the O(N²) double loop
    n_pairs = _count_theiler_pairs(n, idx, theiler)

    C ./= n_pairs   # normalise to [0,1]

    # Log-log
    # Filter out sparse noisy pairs at tiny epsilons
    mask = C .* n_pairs .> 100
    logε = log10.(ε_vals[mask])
    logC = log10.(C[mask])

    # Identify scaling region: flattest window (minimum residual variance around a line)
    # A true power law has constant slope; flattest region = best scaling region.
    n_good = length(logε)
    window = max(8, n_good ÷ 3)
    min_var = Inf
    slope_region = 1:min(window, n_good)

    # Skip the first 15% of points to avoid small-number statistics noise
    i_start = max(1, n_good ÷ 6)

    for i in i_start:(n_good - window + 1)
        rng = i:(i + window - 1)
        x = logε[rng]; y = logC[rng]
        slope = _linfit_slope(x, y)
        x̄ = mean(x)
        residual_var = sum((y[k] - (mean(y) + slope * (x[k] - x̄)))^2 for k in eachindex(x))
        if residual_var < min_var
            min_var = residual_var
            slope_region = rng
        end
    end

    # Takens estimator in scaling region
    # MLE: d = -1 / mean(ln(d / ε_max)) for distances < ε_max
    # We approximate it from the cumulative distribution C(ε)
    # E[ln(d/R)] ≈ ∫ ln(ε/R) dC(ε) / C(R)

    # Pick the upper bound of the slope region as our R
    i_R = slope_region[end]
    R = ε_vals[mask][i_R]

    # Approximate Takens estimator using the histogram of distances
    sum_log_dist = C[mask][1] * (logε[1] * log(10))
    for i in 2:i_R
        count_diff = C[mask][i] - C[mask][i-1]
        if count_diff > 0
            # Midpoint log distance
            mid_log_ε = (logε[i] + logε[i-1]) / 2.0
            sum_log_dist += count_diff * (mid_log_ε * log(10))
        end
    end

    n_R = C[mask][i_R]
    if n_R > 0
        mean_log_d = sum_log_dist / n_R
        d₂ = -1.0 / (mean_log_d - log(R))
    else
        d₂ = _linfit_slope(logε[slope_region], logC[slope_region])
    end

    return d₂, logC, logε, slope_region
end

function _count_theiler_pairs(n::Int, idx, theiler::Int)
    theiler == 0 && return n * (n - 1) ÷ 2
    isa(idx, AbstractUnitRange) && return max(0, n - theiler) * max(0, n - theiler + 1) ÷ 2
    # Subsampled: O(n log n) via binary search per row
    cnt = 0
    for i in 1:n
        j0 = searchsortedfirst(idx, idx[i] + theiler)
        cnt += max(0, n - j0 + 1)
    end
    return cnt
end

function _linfit_slope(x, y)
    n = length(x)
    n < 2 && return NaN
    x̄ = mean(x)
    ȳ = mean(y)
    slope = dot(x .- x̄, y .- ȳ) / dot(x .- x̄, x .- x̄)
    return slope
end
